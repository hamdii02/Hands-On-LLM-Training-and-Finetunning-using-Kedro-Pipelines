# Part 3: Modern Techniques

This part implements modern Transformer optimizations including RMSNorm, RoPE (Rotary Position Embedding), SwiGLU activation, and KV caching for efficient inference.

## 📁 Contents

### Modern Components
- **`rmsnorm.py`** - RMSNorm (Root Mean Square Layer Normalization)
- **`rope_custom.py`** - RoPE cache + apply (Rotary Position Embedding)
- **`swiglu.py`** - SwiGLU FFN (Swish-Gated Linear Unit)
- **`kv_cache.py`** - KV cache + rolling buffer for efficient inference

### Architecture
- **`attn_modern.py`** - Attention with RoPE, sliding window, sink tokens, optional KV cache
- **`block_modern.py`** - Modern block = (RMSNorm|LN) + modern attention + (SwiGLU|GELU)
- **`model_modern.py`** - GPTModern wrapper with feature flags

### Utilities
- **`tokenizer.py`** - Local byte-level tokenizer (self-contained)
- **`utils.py`** - Utility functions

### Demos
- **`demo_generate.py`** - Simple generation demo (shows KV cache + sliding window)

### Tests
- **`tests/test_rmsnorm.py`** - RMSNorm functionality tests
- **`tests/test_rope_apply.py`** - RoPE application tests
- **`tests/test_kvcache_shapes.py`** - KV cache shape validation

## 🚀 Quick Start

```bash
cd 03-modern-techniques

# Run all tests
python orchestrator.py

# Run tests + generation demo
python orchestrator.py --demo

# Manual generation demo with all modern features
python demo_generate.py --rmsnorm --rope --swiglu --sliding_window 64 --sink 4 --tokens 200
```

## 🎯 Learning Objectives

- **RMSNorm**: More stable alternative to LayerNorm
- **RoPE**: Relative positional encoding that generalizes to longer sequences
- **SwiGLU**: Enhanced activation function for better performance
- **KV Caching**: Efficient inference by caching key-value pairs
- **Sliding Window**: Attention mechanism for handling long sequences
- **Sink Tokens**: Special tokens that can attend to all positions

## ⚙️ Modern Features

- **Sliding Window Attention**: Process longer sequences efficiently
- **KV Cache**: Dramatically speeds up autoregressive generation
- **RoPE**: Better position encoding that scales to longer contexts
- **SwiGLU**: Improved activation function over GELU/ReLU
- **RMSNorm**: Simpler, more stable normalization

## 📝 Notes

All imports are LOCAL. Run from inside the directory. The demo shows KV cache effectiveness and sliding window attention in action.