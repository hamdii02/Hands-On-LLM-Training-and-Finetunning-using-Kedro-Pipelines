# Part 5: Mixture of Experts (MoE)

This part implements Mixture of Experts architecture, enabling models to scale parameters while maintaining computational efficiency through sparse expert routing.

## 📁 Contents

### Core MoE Components
- **`gating.py`** - Router/gating (top-k) + load-balancing auxiliary loss
- **`experts.py`** - MLP experts (SwiGLU or GELU)
- **`moe.py`** - Mixture-of-Experts layer (dispatch/combine)
- **`block_hybrid.py`** - Hybrid dense+MoE block examples

### Demo
- **`demo_moe.py`** - Small forward pass demo + routing histogram

### Tests
- **`tests/test_gate_shapes.py`** - Gating mechanism shape tests
- **`tests/test_moe_forward.py`** - MoE forward pass tests
- **`tests/test_hybrid_block.py`** - Hybrid block functionality tests

## 🚀 Quick Start

```bash
cd 05-mixture-of-experts

# Run unit tests
python orchestrator.py

# Run tests + MoE demo
python orchestrator.py --demo

# Manual MoE demo with custom parameters
python demo_moe.py --tokens 6 --hidden 128 --experts 4 --top_k 1
```

## 🎯 Theory Overview

### Core Concepts
- **Experts**: Multiple parallel MLPs; each token activates only a small subset (top-k) → sparse compute
- **Gate/Router**: Scores each token across experts; picks top-k and assigns weights via softmax
- **Dispatch/Combine**: Send tokens to chosen experts, run their MLP, combine results using gate weights
- **Load Balancing**: Encourage uniform expert usage with auxiliary loss

### Architecture Integration
In a full transformer block, the order is:
```
[LayerNorm] → [Self-Attention] → [Residual Add]
           → [LayerNorm] → [Feed-Forward Block (Dense or MoE)] → [Residual Add]
```

Our MoE layer is a drop-in replacement for the dense feed-forward block.

## ⚙️ Load Balancing Loss

A common auxiliary loss (Switch Transformer) is:
```
L_aux = E * Σ (importance * load)
```
where:
- *importance* = avg gate probability per expert
- *load* = fraction of tokens routed as primary to that expert

## 🏗️ Hybrid Architectures

MoE need not replace every FFN — use it in alternating layers or blend outputs:
```python
y = α * Dense(x) + (1 − α) * MoE(x)
```

## 📊 Benefits

- **Parameter Scaling**: More parameters without proportional compute increase
- **Specialization**: Different experts can learn different patterns  
- **Efficiency**: Sparse activation reduces computational cost

## 📝 Implementation Notes

- **Single-GPU Friendly**: Everything kept on one device for simplicity
- **Dispatch Simulation**: Uses indexing/masking instead of distributed all-to-all communication
- **Production Scaling**: Real implementations distribute experts across GPUs (expert parallelism)

**Milestone**: Integrate this MoE layer in place of a dense feed-forward in a transformer block and compare efficiency/accuracy trade-offs.
