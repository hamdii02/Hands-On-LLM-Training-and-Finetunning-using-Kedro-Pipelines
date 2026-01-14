# Part 7: Reward Modeling

This part implements reward modeling for RLHF (Reinforcement Learning from Human Feedback), including preference data loading, Bradley-Terry loss, and reward model training.

## 📁 Contents

### Core RM Components
- **`data_prefs.py`** - HuggingFace preference dataset loader (+ tiny fallback)
- **`collator_rm.py`** - Pairwise tokenization → (positive, negative) tensors
- **`model_reward.py`** - Reward model (Transformer encoder → scalar reward)
- **`loss_reward.py`** - Bradley-Terry & margin-ranking losses

### Training & Evaluation
- **`train_rm.py`** - Minimal one-GPU training on preference pairs
- **`eval_rm.py`** - Sanity checks & simple accuracy on validation set

### Tests
- **`tests/test_bt_loss.py`** - Bradley-Terry loss implementation tests
- **`tests/test_reward_forward.py`** - Reward model forward pass tests

## 🚀 Quick Start

```bash
cd 07-reward-modeling

# Run unit tests
python orchestrator.py

# Run tests + reward model demo
python orchestrator.py --demo
```

The demo will:
1. Train a reward model on preference data
2. Evaluate on train and test splits
3. Save checkpoint for use in RLHF (Parts 8-9)

## 🎯 Learning Objectives

- **Preference Learning**: Training models on human preference data
- **Bradley-Terry Model**: Statistical model for pairwise comparisons  
- **Reward Model Architecture**: Converting language models to reward predictors
- **Preference Dataset Processing**: Loading and formatting comparison data

## ⚙️ Reward Modeling Pipeline

### 1. Preference Data
Training data consists of pairs: (prompt, chosen_response, rejected_response)
- **Chosen**: Human-preferred response
- **Rejected**: Less preferred response
- **Prompt**: The original instruction/question

### 2. Model Architecture
- Start with pre-trained language model
- Add reward head (linear layer → scalar)
- Remove language modeling head
- Output single reward score per sequence

### 3. Training Objective
**Bradley-Terry Loss**:
```python
loss = -log(sigmoid(r_chosen - r_rejected))
```

**Margin Ranking Loss** (alternative):
```python
loss = max(0, margin - (r_chosen - r_rejected))
```

### 4. Evaluation
- **Accuracy**: % of pairs where chosen > rejected
- **Mean Reward Difference**: Average gap between chosen/rejected
- **Reward Calibration**: Checking score distributions

## 📊 Training Configuration

Default parameters:
- Steps: 300
- Batch size: 8  
- Block size: 256
- Architecture: 2 layers, 2 heads, 128 embedding dim
- Loss: Bradley-Terry (configurable)

## 🔗 Integration

The trained reward model serves as the reward function for:
- **Part 8**: PPO-based RLHF
- **Part 9**: GRPO-based RLHF

## 📝 Notes

All imports are LOCAL. Requires BPE tokenizer from Part 4. The reward model checkpoint is used in subsequent RLHF parts.