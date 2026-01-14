# Part 4: Production Training

This part implements production-ready training features including BPE tokenization, mixed precision training, gradient accumulation, learning rate scheduling, and comprehensive checkpointing.

## 📁 Contents

### Tokenization
- **`tokenizer_bpe.py`** - BPE tokenization (train/save/load)
- **`dataset_bpe.py`** - Streaming dataset + batching & label shift

### Training Optimization
- **`lr_scheduler.py`** - Warmup + cosine decay scheduler
- **`amp_accum.py`** - AMP (autocast+GradScaler) + gradient accumulation helpers
- **`checkpointing.py`** - Save/resume (model/optimizer/scaler/scheduler/tokenizer)
- **`logger.py`** - Logging backends (wandb / tensorboard / noop)

### Core Training
- **`train.py`** - Core training loop (no Trainer API)
- **`sample.py`** - Load checkpoint & generate text

### Tests
- **`tests/test_tokenizer_bpe.py`** - BPE tokenizer tests
- **`tests/test_scheduler.py`** - Learning rate scheduler tests
- **`tests/test_resume_shapes.py`** - Checkpoint resumption tests

## 🚀 Quick Start

```bash
cd 04-production-training

# Run unit tests
python orchestrator.py

# Run tests + training demo
python orchestrator.py --demo

# Manual training with all production features
python train.py --data ../02-basic-gpt-training/tiny.txt --out runs/production-demo --bpe --vocab_size 8000 --epochs 1 --steps 300 --batch_size 16 --block_size 128 --n_layer 2 --n_head 2 --n_embd 128 --mixed_precision --grad_accum_steps 2 --log tensorboard

# Generate from trained model
python sample.py --ckpt runs/production-demo/model_last.pt --tokens 100 --prompt 'Generate a short story'

# View training logs
tensorboard --logdir=runs/production-demo
```

## 📊 Output

- **`runs/`** - Training outputs (checkpoints, logs, tokenizers)
- TensorBoard logs for monitoring training progress

## 🎯 Learning Objectives

- **BPE Tokenization**: Subword tokenization for better vocabulary efficiency
- **Mixed Precision Training**: Faster training with FP16/AMP
- **Gradient Accumulation**: Effective larger batch sizes on limited hardware
- **Learning Rate Scheduling**: Warmup + cosine decay for stable training
- **Comprehensive Checkpointing**: Full state saving/loading for resumable training
- **Production Logging**: Integration with wandb and TensorBoard

## ⚙️ Production Features

- **Automatic Mixed Precision (AMP)**: Speeds up training while maintaining accuracy
- **Gradient Accumulation**: Simulate larger batch sizes
- **BPE Tokenizer**: More efficient vocabulary than byte-level
- **Warmup + Cosine Scheduling**: Better learning rate management
- **State Persistence**: Resume training from any checkpoint
- **Multiple Logging Backends**: wandb, TensorBoard, or none

## 📝 Notes

All imports are LOCAL. The demo creates a complete training run with all production features enabled. Requires prior parts for some dependencies.