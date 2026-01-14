# Part 6: Supervised Fine-Tuning (SFT)

This part implements supervised fine-tuning for instruction-following models, including prompt formatting, dataset loading, curriculum learning, and evaluation metrics.

## 📁 Contents

### Core SFT Components
- **`formatters.py`** - Prompt/response templates for instruction formatting
- **`dataset_sft.py`** - HuggingFace dataset loader (+ tiny fallback) → (prompt, response)
- **`collator_sft.py`** - Causal LM labels with masking for SFT
- **`curriculum.py`** - Length-based curriculum sampler
- **`evaluate.py`** - Simple exact match/F1 metrics

### Training & Sampling
- **`train_sft.py`** - Minimal one-GPU SFT loop (few steps)
- **`sample_sft.py`** - Load checkpoint & generate from instructions

### Tests
- **`tests/test_formatter.py`** - Prompt formatting tests
- **`tests/test_masking.py`** - Label masking validation

## 🚀 Quick Start

```bash
cd 06-supervised-fine-tuning

# Run unit tests
python orchestrator.py

# Run tests + SFT demo
python orchestrator.py --demo
```

## 🎯 Learning Objectives

- **Instruction Formatting**: Converting conversational data into training format
- **Label Masking**: Only compute loss on response tokens, not prompts
- **Curriculum Learning**: Training on shorter sequences first, then longer ones
- **SFT Evaluation**: Measuring instruction-following capability
- **Dataset Processing**: Loading and formatting instruction datasets

## ⚙️ SFT Pipeline

### 1. Data Formatting
Convert instruction-response pairs into a unified format:
```
[INST] <<SYS>>
You are a helpful assistant.
<</SYS>>

What is the capital of France? [/INST] Paris is the capital of France.
```

### 2. Label Masking
- Only compute loss on response tokens
- Mask instruction/system tokens to prevent learning to generate prompts
- Ensures model learns to follow instructions, not repeat them

### 3. Curriculum Learning
- Start with shorter sequences for stable training
- Gradually increase sequence length
- Improves convergence and reduces computational cost

## 📊 Evaluation Metrics

- **Exact Match**: Percentage of responses that exactly match expected output
- **F1 Score**: Token-level F1 between generated and expected responses
- **BLEU/ROUGE**: Optional text similarity metrics

## 🔧 Configuration

The SFT training uses:
- Masked language modeling loss
- Only response tokens contribute to loss
- Curriculum sampling by sequence length
- Simple evaluation on held-out instructions

## 📝 Notes

All imports are LOCAL. This part builds on the tokenization and training infrastructure from previous parts. The demo requires checkpoints from earlier parts for initialization.