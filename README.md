# Hangman Transformer

A character-level Transformer trained to play Hangman via masked language modeling. Built in JAX for TPU/GPU acceleration.

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![JAX](https://img.shields.io/badge/JAX-8A2BE2)

## Overview

The model treats Hangman as a masked language modeling task: given a partial word pattern like `h_n_m__`, predict the missing characters. Training involves generating all possible masked variants of dictionary words (a word with N unique letters produces 2^N training examples), which teaches the model to handle any game state.

Final performance: **63.4% win rate** on the Trexquant benchmark.

## Architecture

The implementation is an 8-layer decoder-only Transformer with several architectural choices optimized for character-level sequence modeling:

**Multi-Query Attention (MQA)**: Rather than maintaining separate K/V projections for each attention head, we use a single shared K/V pair across all query heads. This reduces memory bandwidth during inference without noticeably impacting model quality. Each query head still has its own projection, maintaining the representational capacity of multi-head attention while cutting K/V cache memory by a factor of `n_head`.

**SwiGLU Activation**: The feedforward layers use SwiGLU (Swish-Gated Linear Unit) instead of the standard ReLU/GELU:
```
FFN(x) = (Swish(xW_1) ⊙ xV) W_2
```
This gating mechanism provides multiplicative interactions that help the model learn non-linear character patterns. The FFN dimension is set to 2×`d_model` (vs the standard 4×) to keep parameter counts comparable.

**RMSNorm**: Pre-normalization using Root Mean Square Layer Normalization instead of LayerNorm. RMSNorm skips the mean centering step and only performs scaling:
```
RMSNorm(x) = x / RMS(x) * γ
```
This is computationally simpler and empirically more stable for deep networks.

**Weight Tying**: The output projection layer shares weights with the input embedding matrix. This reduces parameters and acts as a regularizer, forcing the model to learn embeddings that work well in both directions.

### Model Configuration

| Parameter | Value | Notes |
|:----------|:------|:------|
| `d_model` | 512 | Embedding/hidden dimension |
| `n_head` | 8 | Attention heads (MQA: 8 Q heads, 1 K/V head) |
| `n_layer` | 8 | Transformer blocks |
| `block_size` | 25 | Max sequence length (padded word length) |
| `vocab_size` | 28 | `a-z` (26) + `.` (padding) + `_` (mask token) |
| `batch_size` | 4096 | Training batch size |
| **Total parameters** | ~17.3M | |

## Training

### Data Generation

The training data comes from `words_250000_train.txt` (227K words after filtering for length ≤ 25). For each word, we generate masked variants by selecting non-empty subsets of unique characters to hide:

```
Original: "apple"
Variants: "a_ple", "ap_le", "app_e", "appl_", "_pple", "a__le", ...
```

This produces ~100M training examples from the 227K word vocabulary. Each word contributes 2^(unique_chars) - 1 examples, so "apple" generates 31 variants (2^5 - 1).

### Optimization

- **AdamW optimizer**: β₁=0.9, β₂=0.95, ε=1e-8
- **Learning rate schedule**: 10-step warmup to 6e-4, then cosine decay to 6e-5
- **Gradient clipping**: Global norm clipped at 1.0
- **Weight decay**: 0.1, applied only to weight matrices (excluded from biases and normalization parameters)
- **Residual scaling**: Residual connections scaled by (2L)^(-0.5) for training stability

### Training Performance

On a TPU v6e-1:
- **Throughput**: ~650K tokens/sec
- **Step time**: ~158ms per batch
- **Convergence**: <1 hour to final loss
- **Final loss**: ~0.25 (cross-entropy on masked positions)

On an A100 GPU, step time is ~220ms (same batch size).

## Usage

### Installation

```bash
pip install jax jaxlib optax tqdm numpy matplotlib
```

The code auto-detects and uses GPUs/TPUs when available. For CPU-only environments, install `jax[cpu]`.

### Project Structure

```
.
├── utils.py                 # Model architecture, training utilities
├── train.ipynb              # Training loop
├── hangman_api_user.ipynb   # Inference/game interface  
├── words_250000_train.txt   # Dictionary
└── README.md
```

### Training from Scratch

1. Open `train.ipynb`
2. Set `FINAL_TRAIN = True` to train on the full dataset (or `False` for a train/val split)
3. Run all cells
4. Model checkpoints will be saved to `modelparams.pkl`

The training script handles:
- Dictionary filtering (length ≤ 25)
- Masked variant generation
- Data batching and shuffling
- Optimizer initialization with learning rate scheduling
- Periodic validation (if `FINAL_TRAIN = False`)

### Inference

Load the trained model and predict missing characters:

```python
import utils as u

# Initialize character mappings
CHARS = "._abcdefghijklmnopqrstuvwxyz"
c_to_i, i_to_c = u.make_charmap(CHARS)

# Load model
params = u.pickle_load("modelparams.pkl")
cfg = u.TransformerConfig(
    block_size=25, 
    charmap_size=28, 
    n_layer=8, 
    n_head=8, 
    n_embd=512
)

# Predict
pattern = "h_n_m__"  # Current game state
final, guesses = u.predict(params, cfg, c_to_i, i_to_c, pattern, max_guesses=6)

print(f"Pattern: {pattern}")
print(f"Prediction: {final}")
print(f"Guesses: {', '.join(guesses)}")
```

The `predict()` function implements a greedy decoding strategy:
1. At each step, run inference on the current masked pattern
2. Average probability distributions across all masked positions
3. Select the highest-probability character not yet guessed (excluding `.` and `_`)
4. Add the character to the guess list and update the pattern
5. Stop when the word is complete or max guesses exceeded

See `hangman_api_user.ipynb` for the full game loop implementation.

## Implementation Notes

### JAX and Functional Design

The entire model is written in pure JAX using functional programming patterns. This means:
- All functions are stateless and side-effect free
- Model parameters are stored in nested dictionaries (PyTrees)
- The forward pass is JIT-compiled for performance
- Automatic differentiation via `jax.grad` for backpropagation

This design allows the same code to run efficiently on CPUs, GPUs, and TPUs without modification.

### Character Encoding

Characters are encoded as integers via a simple mapping. The model uses three special tokens:
- `.` (ID 0): Padding token for words shorter than `block_size`
- `_` (ID 1): Mask token for unknown characters during inference
- `a-z` (ID 2-27): Letter characters

During training, we pad all words to length 25 with `.` tokens. Loss is computed only on non-padding positions to avoid penalizing the model for predicting padding.

### Attention Masking

Since this is a decoder-only architecture, we could apply causal masking to prevent positions from attending to future positions. However, for the Hangman task, we actually want bidirectional attention—each position should see the entire context when predicting a character. Therefore, we use full (non-causal) attention masks.

## License

MIT License. See `LICENSE` for details.
