# Hangman Transformer

> A high-performance, JAX-based character-level Transformer model designed to master the game of Hangman through masked language modeling.

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![JAX](https://img.shields.io/badge/Accelerated%20with-JAX-8A2BE2)

## Overview

This project implements a purpose-built Transformer architecture to solve the Hangman challenge. Unlike generic language models, this system is optimized specifically for character-level pattern recognition and completion. By treating the game as a **Masked Language Modeling (MLM)** task, the model learns to infer missing characters from partial word states with high accuracy, leveraging the parallel processing capabilities of modern hardware.

## Technical Architecture

The core of the system is a decoder-only Transformer modified for efficiency and convergence speed. The implementation is written in pure **JAX**, utilizing functional programming paradigms for seamless compilation on GPUs and TPUs.

### Key Components

*   **Multi-Query Attention (MQA)**:
    Standard Multi-Head Attention maintains separate Key and Value matrices for every head. This model uses **Multi-Query Attention**, creating separate Query heads but sharing a single Key and Value head across them. This significantly reduces memory bandwidth requirements during inference, allowing for faster token generation without sacrificing model quality.

*   **SwiGLU Activation**:
    We replace the standard ReLU or GELU activation functions with **SwiGLU** (Swish-Gated Linear Unit). SwiGLU adds a gating mechanism to the feed-forward network, which acts as a multiplicative interaction that improves the model's ability to learn complex, non-linear character relationships.

*   **RMSNorm**:
    **Root Mean Square Layer Normalization** is applied before each sub-layer (Attention and MLP). RMSNorm is computationally simpler than LayerNorm (it effectively scales invariance without centering) and provides better numerical stability for deeper networks.

*   **Weight Tying**:
    The weights of the output projection layer are tied to the input character embedding matrix. This regularization technique not only reduces the total parameter count but also forces the model to learn a richer, more semantic latent space for character representations.

### Hyperparameters

The final model configuration is tuned for a balance of capacity and inference speed:

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| `d_model` | **512** | Embedding dimension |
| `n_head` | **8** | Number of attention heads |
| `n_layer` | **8** | Transformer block depth |
| `block_size` | **25** | Maximum context length (word chars) |
| `vocab_size` | **28** | ASCII `a-z` plus `.` (pad) and `_` (mask) |
| `batch_size` | **4096** | Training batch size |
| `parameters` | **~17M** | Total trainable parameters |

## Training Pipeline

### Data Strategy
To ensure robustness, the model is not trained on static word lists. Instead, we generate dynamic **masked variants** for every word in the dictionary `words_250000_train.txt`.
-   **Input**: `a _ p _ e`
-   **Target**: `a p p l e`
-   **Method**: For every word, we randomly sample a bitmask to hide subsets of characters. This effectively expands the dataset size by orders of magnitude (2^N variants per word), teaching the model to recover from any possible game state.

### Optimization
*   **Optimizer**: AdamW (`b1=0.9`, `b2=0.95`, `eps=1e-8`).
*   **Schedule**: Warm-up phase (10 steps) followed by Cosine Decay.
*   **Regularization**: Global gradient clipping (norm 1.0) and selective weight decay (0.1) applied only to kernels (matrices), excluding biases and RMSNorm scales.

## Performance

The model utilizes JAX's `jit` (Just-In-Time) compilation to achieve rapid training throughput.

*   **Throughput**: ~650,000 tokens/second (TPU v6e-1).
*   **Heartbeat**: ~158ms per batch update.
*   **Final Accuracy**: **63.4% Win Rate** on the Trexquant Hangman benchmark (unseen test set).
*   **Training Time**: < 1 hour to convergence.

## Installation & Usage

### Prerequisites
Ensure you have Python installed with the required JAX dependencies.
```bash
pip install jax jaxlib optax tqdm numpy matplotlib
```
*Note: This configuration works out-of-the-box on Google Colab with GPU/TPU runtimes.*

### Project Structure

```text
.
├── utils.py                 # Core model definition (Transformer, MQA, Data Loaders)
├── train.ipynb              # Training script and validation loop
├── hangman_api_user.ipynb   # Inference and game simulation notebook
├── words_250000_train.txt   # Dictionary file
└── README.md                # Documentation
```

### Training
To reproduce the model results:
1.  Open `train.ipynb`.
2.  Set `FINAL_TRAIN = True` to train on the full dataset, or `False` for a train/val split.
3.  Run all cells. The script will automatically filter the dictionary, generate masked dataset variants, and start the training loop.
4.  Final model weights will be saved to `modelparams.pkl`.

### Running Inference
To use the pre-trained model for prediction, you can run the following snippet (or check `hangman_api_user.ipynb`):

```python
import utils as u
import jax.numpy as jnp

# 1. Setup Environment
CHARS = "._abcdefghijklmnopqrstuvwxyz"
c_to_i, i_to_c = u.make_charmap(CHARS)

# 2. Load Model
# Ensure 'modelparams.pkl' is in your directory
params = u.pickle_load("modelparams.pkl")
cfg = u.TransformerConfig(block_size=25, charmap_size=28, n_layer=8, n_head=8, n_embd=512)

# 3. Predict
# Input: Active game state with '_' as placeholders for unknown letters
# Example: "h_n_m__" -> "hangman"
current_pattern = "h_n_m__"
final_pattern, guesses = u.predict(params, cfg, c_to_i, i_to_c, current_pattern, max_guesses=6)

print(f"Input: {current_pattern}")
print(f"Prediction: {final_pattern}")
print(f"Guessed letters: {guesses}")
```

## License

This project is open-sourced under the **MIT License**. See the `LICENSE` file for details.
