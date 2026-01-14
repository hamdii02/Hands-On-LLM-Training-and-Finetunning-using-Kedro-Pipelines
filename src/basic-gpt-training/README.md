# Part 2: Basic GPT Training

This part implements a minimal GPT model with training, evaluation, and text generation capabilities using a byte-level tokenizer.

## 📁 Contents

### Core Components
- **`tokenizer.py`** - Byte-level tokenizer (0..255)
- **`dataset.py`** - Dataset + batching + shift
- **`model_gpt.py`** - Tiny GPT: token/position embeddings + blocks + head
- **`utils.py`** - Sampling helpers (top-k/top-p)

### Training & Evaluation
- **`train.py`** - Training loop with validation eval & checkpointing
- **`sample.py`** - Text generation from a checkpoint
- **`eval_loss.py`** - Evaluate loss on a file/checkpoint

### Tests
- **`tests/test_tokenizer.py`** - Round-trip encode/decode
- **`tests/test_dataset_shift.py`** - Label shift sanity check

## 🚀 Quick Start

```bash
cd 02-basic-gpt-training

# Train a small model
python train.py --data tiny.txt --steps 300 --sample_every 100

# Generate text from checkpoint
python sample.py --ckpt runs/min-gpt/model_best.pt --tokens 200 --prompt 'Once upon a time '

# Evaluate final validation loss
python eval_loss.py --data tiny.txt --ckpt runs/min-gpt/model_best.pt --iters 50 --block_size 128
```

## 📊 Output

- **`runs/`** - Created at runtime, contains checkpoints & logs

## 🎯 Learning Objectives

- Understanding GPT architecture
- Implementing training loops
- Tokenization strategies
- Text generation techniques (top-k, top-p sampling)
- Model checkpointing and evaluation
- Dataset preparation and batching

## ⚙️ Configuration

The orchestrator runs with these default parameters:
- Steps: 400
- Batch size: 32
- Block size: 128
- Layers: 2
- Heads: 2
- Embedding dimensions: 128

## 📝 Notes

All imports are LOCAL. Run from inside the directory. Checkpoints are saved to `runs/min-gpt/`.