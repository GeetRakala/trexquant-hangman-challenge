#utils.py

from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Iterable
import os, pickle, random, time, json, platform
import numpy as np
from functools import partial
from tqdm import tqdm
import jax
import jax.numpy as jnp
import optax
import matplotlib.pyplot as plt


# Notation used below
# B = batch size
# T = sequence length (block_size)
# V = vocab size (charmap_size)
# C = embedding dim (n_embd)
# N = number of rows
# NH = number of heads (n_head)
# HS = head size = C // NH
# Shapes appear like (B, T, C)

# =====================
# TransformerConfig
# =====================

@dataclass(frozen=True)
class TransformerConfig:
    block_size: int   # T
    charmap_size: int # V
    n_layer: int
    n_head: int       # NH
    n_embd: int       # C

# =====================
# Data
# =====================

def read_words(path: str) -> List[str]:
    # Read one token per line. Strip whitespace and drop empties.
    with open(path, "r") as f:
        return [w.strip() for w in f if w.strip()]

def filter_and_shuffle(words: List[str], max_length: int, rng_seed: int = 42) -> List[str]:
    # Keep words with len <= max_length and shuffle.
    words = [w for w in words if len(w) <= max_length]
    rnd = random.Random(rng_seed); rnd.shuffle(words)
    return words

def make_charmap(chars: Iterable[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    # Build char to id maps for all characters.
    char_list = list(dict.fromkeys(chars))
    c2i = {c: i for i, c in enumerate(char_list)}
    i2c = dict(enumerate(char_list))
    return c2i, i2c

def make_padded(words: List[str], block_size: int) -> List[str]:
    # Right pad with '.' and clip to length T.
    out = []
    for w in words:
        w = w + "." * max(0, block_size - len(w))  # pad up to T
        out.append(w[:block_size])                 # enforce T
    return out

def masked_variants(word: str) -> List[Tuple[str, str]]:
    # For a single padded word, create (masked, target) pairs by masking
    # all nonempty subsets of the unique letters (ignore '.').
    if not word: return []
    uniq = list(set(word) - {"."})
    res = []
    for mask_bits in range(1, 1 << len(uniq)):
        mask_set = {uniq[j] for j in range(len(uniq)) if mask_bits & (1 << j)}
        masked = "".join("_" if c in mask_set else c for c in word)
        res.append((masked, word))
    return res

def gen_dataset(padded_words: List[str]) -> List[Tuple[str, str]]:
    # Apply masked_variants to all words and flatten.
    ds = []
    for w in padded_words:
        ds.extend(masked_variants(w))
    return ds

def encode_dataset(dataset: List[Tuple[str, str]], c_to_i: Dict[str, int]):
    # Encode characters using c_to_i.
    X = np.array([[c_to_i[c] for c in w] for (w, _) in dataset], dtype=np.int32)
    Y = np.array([[c_to_i[c] for c in y] for (_, y) in dataset], dtype=np.int32)
    return X, Y

def pickle_dump(obj, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def pickle_load(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")

# =====================
# Model
# =====================

def rms_norm(x, scale, eps=1e-6):
    # RMSNorm on the last dim.
    rms = jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * scale   # (B,T,C) * (C) = (B,T,C)

def silu(x):
    return x * jax.nn.sigmoid(x)

def init_normal(key, shape, std):
    return std * jax.random.normal(key, shape)

def init_params(key, cfg: TransformerConfig) -> Dict:
    """
    Init RMSNorm + SwiGLU + multi query attention weights.
    Layout:
      wte: (V, C) token embeddings
      wpe: (T, C) position embeddings (kept for symmetry)
      blocks: tuple of per layer dicts
      rms_f_g: (C,) final RMSNorm scale
    """
    k = jax.random.split(key, 3 + cfg.n_layer)
    p = {}
    p["wte"] = init_normal(k[0], (cfg.charmap_size, cfg.n_embd), 0.02) # (V,C)
    p["wpe"] = init_normal(k[1], (cfg.block_size, cfg.n_embd), 0.00) # (T,C)
    blocks = []
    nh = cfg.n_head
    hs = cfg.n_embd // nh
    std_base = 0.02
    # Slightly shrink residual branches for stability on deep stacks
    res_scale = (2 * cfg.n_layer) ** -0.5

    for i in range(cfg.n_layer):
        kk = jax.random.split(k[2 + i], 6)
        # MQA: per head Q, shared K/V
        Wq = init_normal(kk[0], (cfg.n_embd, cfg.n_embd), std_base) # (C,C); NH*HS == C
        Wk = init_normal(kk[1], (cfg.n_embd, hs), std_base) # (C,HS) shared
        Wv = init_normal(kk[2], (cfg.n_embd, hs), std_base) # (C,HS) shared
        Wo = init_normal(kk[3], (cfg.n_embd, cfg.n_embd), std_base * res_scale) # (C,C)

        # SwiGLU MLP sized to keep param count close to a 4C MLP
        ffn_dim = 2 * cfg.n_embd
        W_in  = init_normal(kk[4], (cfg.n_embd, 2 * ffn_dim), std_base)  #(C,4C) split into (u,v)
        W_out = init_normal(kk[5], (ffn_dim, cfg.n_embd), std_base * res_scale) # (2C,C)

        rms1_g = jnp.ones((cfg.n_embd,))    # (C,)
        rms2_g = jnp.ones((cfg.n_embd,))    # (C,)
        res_attn = jnp.array(res_scale, dtype=jnp.float32) # scalar
        res_mlp  = jnp.array(res_scale, dtype=jnp.float32) # scalar

        blocks.append(dict(
            Wq=Wq, Wk=Wk, Wv=Wv, Wo=Wo,
            W_in=W_in, W_out=W_out,
            rms1_g=rms1_g, rms2_g=rms2_g,
            res_attn=res_attn, res_mlp=res_mlp
        ))
    p["blocks"] = tuple(blocks)
    p["rms_f_g"] = jnp.ones((cfg.n_embd,))   # (C,)
    return p

def embed(idx, wte, wpe):
    """
    Token + position embedding.
    idx: (B,T) -> (B,T,C)
    """
    tok = wte[idx]     # (B,T,C)
    pos = jnp.arange(idx.shape[1])  # (T,)
    pos_emb = wpe[pos]   # (T,C)
    return tok + pos_emb  # (B,T,C)

def attn_mqa(qh, k_shared, v_shared, head_dim):
    """
    Multi query Attention with shared K/V.
    qh: (B,NH,T,HS), k_shared/v_shared: (B,1,T,HS) -> (B,NH,T,HS)
    """
    scale = 1.0 / jnp.sqrt(head_dim)
    kh = jnp.broadcast_to(k_shared, qh.shape)
    vh = jnp.broadcast_to(v_shared, qh.shape)
    att = jnp.einsum("bnth,bnsh->bnts", qh, kh) * scale  # (B,NH,T,T)
    att = jax.nn.softmax(att, axis=-1)
    return jnp.einsum("bnts,bnsh->bnth", att, vh)

def block_forward(pb, x, cfg):
    """
    One transformer block:
      RMSNorm -> MQA -> residual
      RMSNorm -> SwiGLU -> residual
    """
    nh = cfg.n_head
    C  = cfg.n_embd
    hs = C // nh

    # Pre-attn norm
    y = rms_norm(x, pb["rms1_g"])

    # Projections
    q = jnp.einsum("btc,cd->btd", y, pb["Wq"]) # (B,T,C)
    k = jnp.einsum("btc,cd->btd", y, pb["Wk"]) # (B,T,HS)
    v = jnp.einsum("btc,cd->btd", y, pb["Wv"]) # (B,T,HS)

    # Heads: Q per head, shared K/V
    qh = jnp.transpose(q.reshape(q.shape[0], q.shape[1], nh, hs), (0,2,1,3))  #(B,NH,T,HS)
    k1 = k[:, None, :, :]   # (B,1,T,HS)
    v1 = v[:, None, :, :]   # (B,1,T,HS)

    # Attention
    ah = attn_mqa(qh, k1, v1, hs)  # (B,NH,T,HS)

    # Merge heads
    a = jnp.transpose(ah, (0, 2, 1, 3)).reshape(y.shape)   # (B,T,C)

    # Out proj + scaled residual
    a = jnp.einsum("btc,cd->btd", a, pb["Wo"]) # (B,T,C)
    x = x + pb["res_attn"] * a

    # MLP branch
    y = rms_norm(x, pb["rms2_g"])
    uv = jnp.einsum("btc,cd->btd", y, pb["W_in"])  # (B,T,2*ffn_dim)
    u, v = jnp.split(uv, 2, axis=-1)  # (B,T,ffn_dim) each
    h = silu(u) * v
    m = jnp.einsum("btc,cd->btd", h, pb["W_out"])   # (B,T,C)
    x = x + pb["res_mlp"] * m
    return x

def model_forward(params, cfg: TransformerConfig, idx):
    """
    Full forward pass to vocab logits.
    idx: (B,T) -> logits: (B,T,V)
    """
    x = embed(idx, params["wte"], params["wpe"])
    for b in params["blocks"]:
        x = block_forward(b, x, cfg)
    x = rms_norm(x, params["rms_f_g"])
    # Weight tying: use token embeddings as output weights
    return jnp.einsum("btc,vc->btv", x, params["wte"])

# =====================
# Losses / metrics
# =====================

def cross_entropy(logits, labels):
    # Per token CE. logits: (B,T,V), labels: (B,T).
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels)

def loss_fn(params, cfg, batch, pad_id):
    # Average CE over non-pad tokens (pad is '.').
    # batch['x'], batch['y']: (B,T)
    logits = model_forward(params, cfg, batch["x"])
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, batch["y"])  # (B, T)
    mask = (batch["x"] != pad_id).astype(loss.dtype)
    return jnp.sum(loss * mask) / jnp.sum(mask)

@partial(jax.jit, static_argnames=("cfg",))
def batch_loss(params, cfg, batch, pad_id):
    # Jitted loss over a batch dict.
    logits = model_forward(params, cfg, batch["x"])
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, batch["y"])
    mask = (batch["x"] != pad_id).astype(loss.dtype)
    return jnp.sum(loss * mask) / jnp.sum(mask)

def accuracy_hidden(params, cfg, features, labels, underscore_id):
    # Accuracy only where input had '_' (masked positions).
    # Returns scalar in [0, 1].
    logits = model_forward(params, cfg, features)
    preds = jnp.argmax(logits, axis=-1)
    mask = (features == underscore_id)
    correct = jnp.sum((preds == labels) * mask)
    total = jnp.maximum(jnp.sum(mask), 1)
    return (correct / total).astype(jnp.float32)

@partial(jax.jit, static_argnames=("cfg",))
def eval_metrics(params, cfg, val_x, val_y, underscore_id, pad_id):
    # Compute (acc, loss) on a validation slice.
    logits = model_forward(params, cfg, val_x)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, val_y)
    mask = (val_x != pad_id).astype(loss.dtype)
    loss = jnp.sum(loss * mask) / jnp.sum(mask)
    acc = accuracy_hidden(params, cfg, val_x, val_y, underscore_id)
    return acc, loss

# =====================
# Optimizer
# =====================

def tree_is_2d_or_more(x):
    # Weight decay mask: only tensors with ndim >= 2 (no biases/scales).
    return isinstance(x, jnp.ndarray) and (x.ndim >= 2)

def build_optimizer(params, weight_decay, lr_schedule):
    # AdamW with global norm clipping and parameter wise decay mask.
    weight_mask = jax.tree_map(tree_is_2d_or_more, params)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=lr_schedule, b1=0.9, b2=0.95, eps=1e-8,
                    weight_decay=weight_decay, mask=weight_mask),
    )
    return tx, tx.init(params)

# =====================
# Batching
# =====================

def batch_indices(n, bs):
    # slices [i, i+bs) over n items.
    for i in range(0, n, bs):
        yield slice(i, min(i + bs, n))

def data_iter(features, labels, bs, shuffle=True, seed=0):
    # minibatch iterator.
    n = features.shape[0]; idx = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed); rng.shuffle(idx)
    for sl in batch_indices(n, bs):
        ids = idx[sl]
        yield dict(x=features[ids], y=labels[ids])

# =====================
# Train step
# =====================

def make_train_step(tx):
    @partial(jax.jit, static_argnames=("cfg","pad_id"))
    def _train_step(params, opt_state, cfg, batch, pad_id):
        lval, grads = jax.value_and_grad(loss_fn)(params, cfg, batch, pad_id)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, lval
    return _train_step

# =====================
# Eval helpers
# =====================

def full_eval(params, cfg, X, Y, pad_id, batch_size=4096, limit=100_000):
    n = min(len(X), limit)
    losses = []
    for i in tqdm(range(0, n, batch_size)):
        sl = slice(i, min(i + batch_size, n))
        batch = dict(x=X[sl], y=Y[sl])
        l = float(jax.block_until_ready(batch_loss(params, cfg, batch, pad_id)))
        losses.append(l)
    print(np.mean(losses))

# =====================
# Inference
# =====================

def predict(params, cfg, c_to_i, i_to_c, word, max_guesses=6, verbose=False):
    """
    Greedy letter-guessing:
      - Average distributions over '_' positions.
      - Pick the highest-prob letter not yet guessed and not in {'.','_'}.
    Returns (final_masked, guesses).
    """
    guesses = []
    while True:
        # Hide letters not yet guessed (keep '.' visible)
        masked_word = "".join("_" if c != "." and c not in guesses else c for c in word)
        if verbose: print("masked_word", masked_word, guesses)

        # Done if fully revealed or we've used up wrong guesses
        if masked_word == word: break
        if len([g for g in guesses if g not in word]) >= max_guesses: break

        # Run model on the current mask
        encoded = jnp.array([[c_to_i[c] for c in masked_word]], dtype=jnp.int32) # (1,T)
        logits = model_forward(params, cfg, encoded)[0]   # (T,V)
        probs = jax.nn.softmax(logits, axis=-1)  # (T,V)

        # Only look at '_' positions
        mask = np.array([c == "_" for c in masked_word], dtype=bool)
        sel = probs[mask]  # (U, V)
        if sel.shape[0] == 0: break

        # Pool across all masked positions
        ensemble = jnp.mean(sel, axis=0)  # (V,)

        # Rank vocab
        topv, topi = jax.lax.top_k(ensemble, cfg.charmap_size)
        topv = np.array(topv); topi = np.array(topi)

        # Pick next letter
        for idx in topi:
            letter = i_to_c[int(idx)]
            if letter not in guesses and letter not in [".","_"]:
                guesses.append(letter)
                # Stop early if correct, or if we just hit the wrong-guess cap
                wrongs = len([g for g in guesses if g not in word])
                if letter in word or wrongs == max_guesses:
                    break

        if verbose:
            shown = ", ".join(f"'{i_to_c[int(i)]}': {float(v)*100:.2f}%" for i,v in zip(topi[:10], topv[:10]))
            print("Guess:", shown)

    return masked_word, guesses

def compute_winrate(params, cfg, c_to_i, i_to_c, words: List[str], max_guesses=6):
    wins = 0; total = 0
    pbar = tqdm(words)
    for w in pbar:
        masked_word, _ = predict(params, cfg, c_to_i, i_to_c, w, max_guesses=max_guesses, verbose=False)
        wins += int(masked_word == w); total += 1
        pbar.set_description(f"Win rate: {wins/total*100:.2f}%")
