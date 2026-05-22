# Nemotron 3 Nano Omni – JAX Implementation

A **simple, minimalistic, and explainable** implementation of Nemotron 3 Nano Omni in JAX/Flax NNX.

Nemotron 3 Nano Omni is an efficient hybrid Mamba-Transformer model with Mixture-of-Experts (MoE) and full multimodal support (vision + audio + text), designed for agentic reasoning. This codebase prioritizes **clarity and educational value** over performance optimization, making it ideal for understanding how modern hybrid multimodal architectures work.

---

## 🎯 Project Goals

- **Explainability**: Every design choice is documented with clear comments.
- **Minimalism**: Unnecessary abstractions and optimizations are removed; only the essential concepts remain.
- **Reproducibility**: Small default dimensions allow full training on CPU/GPU without enterprise infrastructure.
- **Educational**: Serve as a reference for understanding Nemotron 3 Nano and hybrid LLM architectures.

---

## 🏗️ Architecture Overview

### Hybrid Stack Pattern

The model alternates between two types of mixer blocks:

- **Mamba 2 Blocks**: State-space models (SSMs) with linear-time complexity
- **Grouped-Query Attention (GQA)**: Efficient causal self-attention with fewer KV heads

Each mixer is followed by a **Sparse Mixture-of-Experts (MoE)** layer.

### Key Components

#### 1. **Mamba 2 Blocks** (`mamba_2.py`)
- State-space model layer with selective scanning
- Processes sequences efficiently in O(n) time
- Uses input-dependent gating for selective computation

#### 2. **Grouped-Query Attention** (`attention.py`)
- Causal masking (decoder-only) for language modeling
- No positional embeddings (position is carried by recurrent Mamba blocks)
- Multiple query heads but shared KV heads (reduces parameters & memory)

#### 3. **Sparse Mixture-of-Experts** (`moe.py`)
- **Routed Experts**: Fine-grained expert specialization via granularity factors
- **Shared Experts**: Always-on experts for stable computation
- **Sigmoid Gating**: Independent gate scores per expert (not softmax)
- **Squared-ReLU**: Stronger nonlinearity in expert FFNs
- **Bias-based Load Balancing**: Avoids auxiliary loss engineering

#### 4. **Hybrid Model** (`nemotron.py`)
- Configurable layer pattern (e.g., Mamba→MoE→Attention→MoE)
- Pre-norm RMSNorm residual connections
- Token embedding with no explicit positional embeddings

#### 5. **Vision Encoder** (`vision_encoder.py`)
- ViT-style image encoder inspired by C-RADIOv4-H
- 16×16 patch embedding with Conditional Positional Encoding (CPE)
- Pixel-shuffle 4× spatial downsampling to reduce token count
- Multi-teacher distillation support (SigLIP2, DINOv3, SAM3)
- 2-layer MLP projector bridges encoder dim to LLM `d_model`

#### 6. **Audio Encoder** (`audio_encoder.py`)
- Conformer-style encoder inspired by Parakeet-TDT-0.6B-v2
- Pure-JAX log-mel spectrogram (no external audio libraries)
- ~8× temporal downsampling via 3 stride-2 conv layers
- Macaron-structure Conformer blocks (½ FFN → Attention → Conv → ½ FFN)
- 2-layer MLP projector bridges encoder dim to LLM `d_model`

#### 7. **Omni Multimodal Model** (`nemotron_omni.py`)
- Assembles vision encoder, audio encoder, and LLM backbone into a single model
- Token fusion: `[visual tokens | audio tokens | text tokens]` as a unified prefix
- Any modality is optional — pass `None` to skip vision or audio
- Staged training curriculum described in the paper (Stage 0–6)

---

## 📦 Installation

### Requirements
- Python 3.9+
- JAX/Jax-cpu or Jax-gpu
- Flax
- Optax (for optimization)
- Datasets (for OASST2 conversion script)
- Transformers (for Hugging Face tokenizers)

### Setup

```bash
# Clone or navigate to the project
cd nugie-jax-nemotron-3-nano-omni

# Create and activate virtual environment (optional)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt  # If available
# Or manually:
pip install jax flax optax datasets transformers
```

---

## 🚀 Usage

### Jupyter Notebook and Google Colab

Use the ready notebook at `notebooks/nemotron_jupyter_colab.ipynb`.

Local Jupyter:

```bash
jupyter notebook notebooks/nemotron_jupyter_colab.ipynb
```

Google Colab:

1. Open Colab and upload `notebooks/nemotron_jupyter_colab.ipynb`.
2. Run all cells from top to bottom.
3. In the config cell, use JSONL train/validation file paths for conversational data.

Notes:
- The notebook uses the same training functions as `app.py` (`prepare_datasets`, `train_model`, `evaluate_model`, `generate_reply`).
- For chat SFT-style runs in notebook/Colab, enable `assistant_only_loss=True` in the config cell.

### Training & Evaluation

Run the full pipeline (load data → train → evaluate → chat):

```bash
python app.py \
   --train-jsonl data/oasst2/train.jsonl \
   --val-jsonl data/oasst2/val.jsonl \
   --steps 80 \
   --batch-size 8 \
   --seq-len 64 \
   --tokenizer-name google/byt5-small
```

### Conversation Dataset (OASST2 -> JSONL)

To train on multi-turn chat data with minimal pipeline changes:

1. Convert OASST2 into role-formatted JSONL files:

```bash
python scripts/convert_oasst2_to_jsonl.py \
   --out-dir data/oasst2 \
   --lang en
```

2. Train with conversational JSONL:

```bash
python app.py \
   --train-jsonl data/oasst2/train.jsonl \
   --val-jsonl data/oasst2/val.jsonl \
   --jsonl-text-key serialized_text \
   --steps 80 \
   --batch-size 8 \
   --seq-len 64 \
   --skip-chat
```

`app.py` now trains exclusively from conversational JSONL data while preserving
the same training objective and model pipeline.

### Phase-2: Assistant-Only Loss Masking

For chat SFT-style training, you can mask loss to assistant content tokens only
while keeping the same model architecture.

```bash
python app.py \
   --train-jsonl data/oasst2/train.jsonl \
   --val-jsonl data/oasst2/val.jsonl \
   --jsonl-text-key serialized_text \
   --assistant-only-loss \
   --debug-mask-ratio \
   --debug-mask-every 1 \
   --user-role-tag "<|user|>" \
   --assistant-role-tag "<|assistant|>" \
   --steps 80 \
   --batch-size 8 \
   --seq-len 64 \
   --skip-chat
```

When `--assistant-only-loss` is enabled, user turns and role tags are excluded
from CE loss; assistant turn content remains supervised.

With `--debug-mask-ratio`, training prints a per-batch mask summary line like:

```text
mask-debug supervised=320.0/512 ratio=0.6250
```

This helps verify that new datasets still contain enough assistant-supervised
tokens after role-tag parsing.

At the end of training, it also prints a compact one-line summary across all
batches:

```text
Mask ratio summary min=0.4121 max=0.7031 mean=0.5984
```

**What happens in `app.py`:**

1. **Data Loading**: Loads conversational train/validation JSONL files
2. **Tokenization**: Uses a Hugging Face tokenizer (default: `google/byt5-small`)
3. **Model Training**: Trains the Nemotron model with validation loss tracking
4. **Evaluation**: Computes validation perplexity
5. **Interactive Chat**: Generates text from prompts in the terminal

### Checkpointing

Trained model weights are saved as `.npz` files in `checkpoints/`:

```
checkpoints/
├── step_3.npz        # Model weights after N steps
└── ...
```

### Hugging Face Tokenizer

The project now uses a tokenizer loaded from Hugging Face (`AutoTokenizer` in `app.py`).

- Default tokenizer: `google/byt5-small`
- Override with: `--tokenizer-name <model-or-path>`
- Optional cache: `--tokenizer-cache-dir <path>`

Special token behavior is normalized in code so batching and generation always
have PAD/BOS/EOS IDs available.

---

## 📂 Project Structure

```
nugie-jax-nemotron-3-nano-omni/
├── app.py                          # Training loop, evaluation, interactive chat
├── train_omni.py                   # Staged omni SFT pipeline + RL objective helpers
├── nemotron.py                     # LLM backbone (config + hybrid layers)
├── nemotron_omni.py                # Full multimodal model (vision + audio + text)
├── attention.py                    # Grouped-Query Attention (GQA) implementation
├── mamba_2.py                      # Mamba 2 State-Space Model blocks
├── moe.py                          # Sparse Mixture-of-Experts implementation
├── vision_encoder.py               # ViT-style vision encoder + projector
├── audio_encoder.py                # Conformer-style audio encoder + projector
├── notebooks/
│   └── nemotron_jupyter_colab.ipynb  # Jupyter / Google Colab training notebook
├── scripts/
│   └── convert_oasst2_to_jsonl.py  # OASST2 → role-formatted JSONL converter
├── checkpoints/                    # Saved model weights (.npz files)
├── data/                           # Training datasets (e.g. OASST2 JSONL)
├── LICENSE                         # Apache 2.0
└── README.md                       # This file
```

---

## 🔧 Configuration

Edit hyperparameters in `app.py` or pass via CLI arguments:

```python
# Key config variables (from nemotron.NemotronConfig)
config = NemotronConfig(
    vocab_size=...,                  # Set from len(hf_tokenizer)
    d_model=128,                     # Embedding dimension
    patterns=[...],                  # List of (block_type, repeats) tuples
    num_attention_heads=4,           # Query heads in GQA
    num_kv_heads=1,                  # KV heads (grouped query)
    attention_head_dim=32,           # Per-head dimension
    mamba_d_state=64,                # Mamba SSM state size
    mamba_chunk_size=64,             # Mamba chunk size (seq_len must be divisible)
    num_experts=4,                   # Number of routed MoE experts
    top_k=2,                         # Top-k experts selected per token
    expert_hidden_dim=256,           # Expert FFN hidden dimension
    num_shared_experts=1,            # Always-on shared experts
    granularity_factor=1,            # Expert granularity splitting factor
)
```

---

## 📚 References

This implementation is inspired by:

1. **Nemotron 3 Nano Paper**: "Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning"  
   [arXiv:2512.20848](https://arxiv.org/abs/2512.20848)

2. **Nemotron 3 Nano Omni Paper**: "Nemotron 3 Nano Omni: Efficient and Open Multimodal Intelligence"  
   [arXiv:2604.24954](https://arxiv.org/abs/2604.24954)

3. **Mamba**: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"  
   [arXiv:2312.08636](https://arxiv.org/abs/2312.08636)

4. **Attention Is All You Need**: "Attention Is All You Need"  
   [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

5. **RoPE**: "RoFormer: Enhanced Transformer with Rotary Position Embedding"  
   [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)

6. **MoE Designs**: "DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models", Mixture of Experts (GShard, Switch Transformers)  
   [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)

---

## 📝 License

Apache License 2.0 – See [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

This is primarily an educational project. Feel free to:
- Open issues for bugs or clarifications
- Submit PRs with improvements or additional documentation
- Fork and adapt for your own experiments

---

## ⚠️ Status

**In Progress** – Core architecture is implemented and functional. Ongoing work includes:
- [ ] Performance benchmarking
- [ ] Longer sequence length testing
- [ ] Scaling to larger model sizes
- [ ] Advanced evaluation metrics

---

## 💡 Tips for Experimentation

1. **Start small**: Use default tiny dimensions to verify correctness locally
2. **Monitor loss**: Watch for training instability in early epochs
3. **Ablations**: Try disabling MoE or Mamba layers to understand their contribution
4. **Text generation**: Use the interactive chat to qualitatively assess learned patterns
5. **Checkpoint**: Save model weights frequently during training

---

**Questions or suggestions?** Refer to inline code comments for detailed explanations of each component.
