# 🚀 LLM Training Pipeline

[![Powered by Kedro](https://img.shields.io/badge/powered_by-kedro-ffc900?logo=kedro)](https://kedro.org)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)

## 📚 Overview

A comprehensive **Large Language Model (LLM) training pipeline** built with Kedro that implements transformer architectures from scratch. This project covers the complete journey from basic transformer fundamentals to modern optimization techniques, enabling you to train GPT-style models with state-of-the-art methods.

### 🎯 What You'll Learn & Build

- **Transformer Fundamentals**: Core attention mechanisms, feedforward networks, layer normalization
- **Modern Techniques**: RMSNorm, RoPE (Rotary Position Embedding), SwiGLU, Grouped Query Attention
- **Production Training**: Mixed precision, gradient accumulation, advanced scheduling, checkpointing
- **Multiple Tokenization**: Local BPE training and integration with pre-trained tokenizers (Llama 3, DialoGPT)
- **End-to-End Pipeline**: From raw text → tokenization → model training → text generation

## 🏗️ Pipeline Architecture

### Available Training Pipelines

| Pipeline | Description | Architecture | Use Case |
|----------|-------------|--------------|----------|
| **`basic_gpt`** | Transformer Fundamentals | 2L/2H/128E | Learning & Education |
| **`modern_gpt`** | Advanced Techniques | 6L/8H/512E | Experimentation |
| **`production_gpt`** | Production Ready | 12L/16H/1024E | Real Applications |

### Data Processing Pipeline

| Pipeline | Description | Output |
|----------|-------------|---------|
| **`data_prep_bpe`** | BPE Tokenization & Data Prep | Tokenized training data |
| **`data_prep_byte`** | Byte-level Tokenization | Simple character-level tokens |

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- PyTorch 2.0+

### Quick Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd llm-training-pipeline

# Install dependencies with uv (recommended)
uv sync

# Or with pip
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Prepare Your Data

Place your training text in `data/01_raw/sample_text.txt` or configure a different path in `conf/base/parameters.yml`.

### 2. Run Data Preparation

```bash
# Tokenize and prepare training data
uv run kedro run --pipeline data_prep_bpe
```

This will:
- Load and preprocess your text data
- Create BPE tokenizer (local training or use pre-trained)
- Split into train/validation sets
- Prepare sequences for training

### 3. Train Your Model

Choose from three different training approaches:

#### 🎓 **Basic GPT** (Educational)
```bash
uv run kedro run --pipeline basic_gpt
```
- **Architecture**: 2 layers, 2 heads, 128 embedding dim
- **Training**: 200 steps, small batch size
- **Features**: Basic attention, LayerNorm, GELU
- **Time**: ~2-3 minutes

#### 🔬 **Modern GPT** (Recommended)
```bash
uv run kedro run --pipeline modern_gpt
```
- **Architecture**: 6 layers, 8 heads, 512 embedding dim  
- **Training**: 2000 steps, mixed precision
- **Features**: RMSNorm, RoPE, SwiGLU, Grouped Query Attention
- **Time**: ~10-15 minutes

#### 🏭 **Production GPT** (Full Scale)
```bash
uv run kedro run --pipeline production_gpt
```
- **Architecture**: 12 layers, 16 heads, 1024 embedding dim
- **Training**: 5000 steps, all optimizations
- **Features**: All modern techniques, compilation, advanced scheduling
- **Time**: ~30-60 minutes

## 📊 Output & Results

After training, you'll find:

### Generated Files
- **`data/06_models/`**: Model checkpoints and vocabulary info
- **`data/08_reporting/`**: Training metrics, generated samples, summaries
- **`data/05_model_input/`**: Processed training sequences

### Training Artifacts
```
📁 data/08_reporting/
├── 📄 basic_gpt_training_summary.json     # Training metrics & config
├── 📄 basic_gpt_generated_samples.json   # Generated text samples  
├── 📄 modern_gpt_training_summary.json   # Modern model results
└── 📄 validation_stats.json              # Dataset validation info
```

### Sample Output
```json
{
  "final_train_loss": 2.156,
  "final_val_loss": 2.834,
  "model_parameters": 2847744,
  "generated_samples": [
    "Once upon a time, in a land far away, there lived a wise old wizard..."
  ]
}
```

## ⚙️ Configuration

### Model Configuration (`conf/base/parameters.yml`)

```yaml
# Basic GPT Configuration
basic_gpt_config:
  block_size: 128      # Context length
  n_layer: 2           # Number of transformer layers
  n_head: 2            # Number of attention heads
  n_embd: 128          # Embedding dimension
  dropout: 0.1         # Dropout rate
  use_rmsnorm: false   # Use RMSNorm instead of LayerNorm
  use_swiglu: false    # Use SwiGLU activation
  use_rope: false      # Use Rotary Position Embedding

# Modern GPT Configuration  
modern_gpt_config:
  block_size: 512      # Larger context
  n_layer: 6           # More layers
  n_head: 8            # More attention heads
  n_embd: 512          # Larger embeddings
  dropout: 0.0         # No dropout with modern techniques
  use_rmsnorm: true    # ✅ RMSNorm enabled
  use_swiglu: true     # ✅ SwiGLU enabled
  use_rope: true       # ✅ RoPE enabled
  n_kv_head: 4         # ✅ Grouped Query Attention
  attention_sink: 4    # Keep attention on first 4 tokens
```

### Training Configuration

```yaml
# Training Hyperparameters
basic_training_config:
  batch_size: 4        # Batch size
  learning_rate: 1e-3  # Learning rate
  max_steps: 200       # Training steps
  eval_interval: 50    # Evaluation frequency
  sample_every: 50     # Sample generation frequency
  use_amp: false       # Mixed precision training
  use_compile: false   # PyTorch compilation
```

### Vocabulary Configuration

```yaml
# Tokenization Options
bpe_config:
  vocab_source: "local"                    # "local" or "llama3"
  llama3_model_id: "microsoft/DialoGPT-medium"  # Pre-trained tokenizer
  vocab_size: 8000                        # Local BPE vocabulary size
  special_tokens: ["<s>", "</s>", "<pad>", "<unk>", "<mask>"]
```

## 🔧 Advanced Usage

### Custom Tokenization

#### Use Pre-trained Tokenizer
```yaml
# conf/base/parameters.yml
bpe_config:
  vocab_source: "llama3"
  llama3_model_id: "microsoft/DialoGPT-medium"
```

#### Train Custom BPE
```yaml
# conf/base/parameters.yml  
bpe_config:
  vocab_source: "local"
  vocab_size: 8000
  min_frequency: 2
```

### GPU Training

The pipeline automatically detects and uses GPU if available:

```yaml
# Force CPU training
basic_training_config:
  device: "cpu"

# Force GPU training  
modern_training_config:
  device: "cuda"
  use_amp: true      # Enable mixed precision on GPU
  use_compile: true  # Enable PyTorch compilation
```

### Custom Data

1. **Place your text file** in `data/01_raw/your_text.txt`
2. **Update configuration**:
   ```yaml
   # conf/base/parameters.yml
   raw_text_path: "data/01_raw/your_text.txt"
   ```
3. **Run the pipeline**:
   ```bash
   uv run kedro run --pipeline data_prep_bpe
   uv run kedro run --pipeline modern_gpt
   ```

## 🧪 Modern Techniques Explained

### 🔄 RMSNorm (Root Mean Square Normalization)
- **What**: More stable alternative to LayerNorm
- **Benefits**: Better training stability, faster convergence
- **Usage**: `use_rmsnorm: true`

### 🌀 RoPE (Rotary Position Embedding)
- **What**: Position encoding that preserves relative positions
- **Benefits**: Better handling of long sequences, no position limit
- **Usage**: `use_rope: true`

### ⚡ SwiGLU (Swish-Gated Linear Unit)
- **What**: Advanced activation function with gating
- **Benefits**: Better performance than GELU, used in modern LLMs
- **Usage**: `use_swiglu: true`

### 🎯 Grouped Query Attention (GQA)
- **What**: Efficient attention with fewer KV heads than Q heads
- **Benefits**: Faster inference, reduced memory usage
- **Usage**: `n_kv_head: 4` (with `n_head: 8` gives 2:1 ratio)

### 💾 KV Caching
- **What**: Cache key/value tensors during generation
- **Benefits**: Much faster autoregressive generation
- **Usage**: Automatically enabled during `model.generate()`

## 📈 Performance Comparison

| Configuration | Parameters | Training Time | Loss (Final) | Features |
|---------------|------------|---------------|--------------|----------|
| **Basic GPT** | ~285K | 2-3 min | ~3.2 | LayerNorm, GELU |
| **Modern GPT** | ~2.8M | 10-15 min | ~2.1 | RMSNorm, RoPE, SwiGLU, GQA |
| **Production** | ~22M | 30-60 min | ~1.8 | All optimizations + AMP |

## 🔍 Monitoring & Debugging

### View Training Progress
```bash
# Check logs in real-time
tail -f logs/kedro.log

# View generated samples
cat data/08_reporting/modern_gpt_generated_samples.json
```

### Common Issues & Solutions

#### Out of Memory (OOM)
```yaml
# Reduce batch size
basic_training_config:
  batch_size: 2  # Instead of 4

# Reduce model size
basic_gpt_config:
  n_layer: 2     # Instead of 4
  n_embd: 64     # Instead of 128
```

#### Slow Training
```yaml
# Enable optimizations
modern_training_config:
  use_amp: true      # Mixed precision
  use_compile: true  # PyTorch compilation (2.0+)
  device: "cuda"     # Use GPU
```

#### Poor Generation Quality
- **Increase model size**: More layers, heads, embedding dimensions
- **Train longer**: Increase `max_steps`
- **Better data**: Use larger, higher-quality training corpus
- **Modern techniques**: Enable RMSNorm, RoPE, SwiGLU

## 🧪 Experimentation Ideas

### Architecture Experiments
```yaml
# Experiment with different configurations
experimental_config:
  block_size: 256      # Try different context lengths
  n_layer: 8           # Deeper models
  n_head: 16           # More attention heads
  n_kv_head: 2         # Extreme GQA ratios
  sliding_window: 128  # Sliding window attention
```

### Training Experiments
```yaml
# Try different learning schedules
advanced_training:
  learning_rate: 3e-4  # GPT-style learning rate
  warmup_steps: 500    # Longer warmup
  max_steps: 10000     # Extended training
  grad_clip: 0.5       # Gradient clipping
```

## 🚀 Next Steps

After mastering this pipeline, explore:

1. **Fine-tuning**: Adapt pre-trained models to specific tasks
2. **RLHF**: Human feedback integration for alignment
3. **Mixture of Experts**: Sparse models for efficiency
4. **Multi-GPU Training**: Scale to larger models and datasets
5. **Custom Architectures**: Implement your own transformer variants

## 📚 Learning Resources

- **Attention Is All You Need**: Original transformer paper
- **GPT Papers**: GPT-1, GPT-2, GPT-3 series
- **Modern Techniques**: RMSNorm, RoPE, SwiGLU papers
- **Kedro Documentation**: [kedro.org](https://kedro.org)

## 🤝 Contributing

Feel free to:
- Add new model architectures
- Implement additional modern techniques
- Optimize training performance  
- Improve documentation
- Share interesting experiments

## 📄 License

This project is open source and available under the MIT License.
