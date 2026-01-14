# Part 1: Transformer Fundamentals

This part covers the core building blocks of the Transformer architecture, implementing attention mechanisms, feed-forward networks, and positional encodings from scratch.

## 📁 Contents

### Core Components
- **`pos_encoding.py`** - Positional encodings (learned + sinusoidal)
- **`attn_numpy_demo.py`** - Self-attention math with tiny numbers (NumPy)
- **`single_head.py`** - Single attention head (PyTorch)
- **`multi_head.py`** - Multi-head attention with shape tracing
- **`ffn.py`** - Feed-forward network (GELU, width = mult*d_model)
- **`block.py`** - Complete Transformer block (residuals + LayerNorm)

### Utilities
- **`attn_mask.py`** - Causal mask helpers
- **`vis_utils.py`** - Plotting helpers (matrices & attention maps)

### Demos
- **`demo_mha_shapes.py`** - Prints explicit matrix multiplications & shapes step-by-step
- **`demo_visualize_multi_head.py`** - Saves attention heatmaps per head (grid)

### Tests
- **`tests/test_attn_math.py`** - Correctness: tiny example vs PyTorch single-head
- **`tests/test_causal_mask.py`** - Verifies masking behavior

## 🚀 Quick Start

```bash
cd 01-transformer-fundamentals
python orchestrator.py --visualize
```

The `--visualize` flag runs visualization scripts and saves PNGs to `./out/`.

## 📊 Output

- **`out/`** - Created at runtime, contains images & logs

## 🎯 Learning Objectives

- Understanding self-attention mechanism
- Multi-head attention implementation
- Feed-forward networks in transformers
- Residual connections and layer normalization
- Causal masking for autoregressive models
- Positional encoding strategies

## 📝 Notes

All imports are LOCAL. Run from inside the directory for proper module resolution.