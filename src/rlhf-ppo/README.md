# Part 8: RLHF with PPO

This part implements Reinforcement Learning from Human Feedback (RLHF) using Proximal Policy Optimization (PPO) to align language models with human preferences.

## 📁 Contents

### Core PPO Components  
- **`policy.py`** - Policy model = SFT language model + value head (toy head on logits)
- **`rollout.py`** - Prompt formatting, sampling, log probabilities/KL utilities
- **`ppo_loss.py`** - PPO clipped objective + value loss + entropy + KL penalty
- **`train_ppo.py`** - Single-GPU RLHF loop (tiny, on-policy)
- **`eval_ppo.py`** - Compare reward vs. reference model on validation set

### Tests
- **`tests/test_ppo_loss.py`** - PPO loss computation tests
- **`tests/test_policy_forward.py`** - Policy model forward pass tests

## 🚀 Quick Start

```bash
cd 08-rlhf-ppo

# Run unit tests
python orchestrator.py  

# Run tests + PPO demo (requires SFT + RM checkpoints)
python orchestrator.py --demo
```

**Prerequisites**: Requires checkpoints from:
- Part 6 (SFT model): `../06-supervised-fine-tuning/runs/sft-demo/model_last.pt`
- Part 7 (Reward model): `../07-reward-modeling/runs/rm-demo/model_last.pt`
- Part 4 (BPE tokenizer): `../04-production-training/runs/part4-demo/tokenizer`

## 🎯 Learning Objectives

- **PPO Algorithm**: Clipped policy gradient method for stable RL training
- **Value Function Learning**: Critic network for advantage estimation  
- **KL Regularization**: Preventing policy from deviating too far from reference
- **On-Policy Learning**: Generating and learning from own samples
- **Reward Shaping**: Using human preference rewards to guide training

## ⚙️ PPO Algorithm

### 1. Rollout Generation
- Sample responses from current policy
- Compute rewards using trained reward model
- Calculate advantages using value function

### 2. PPO Loss Components
```python
# Policy loss (clipped)
ratio = π_new(a|s) / π_old(a|s)  
clipped_ratio = clip(ratio, 1-ε, 1+ε)
policy_loss = -min(ratio * A, clipped_ratio * A)

# Value loss  
value_loss = (V(s) - returns)²

# Entropy bonus
entropy_loss = -β * H(π)

# KL penalty (optional)
kl_penalty = α * KL(π_new || π_ref)
```

### 3. Training Loop
1. Generate rollouts from current policy
2. Compute advantages and returns
3. Update policy and value function with PPO
4. Evaluate against reward model and reference

## 📊 Configuration

Default training parameters:
- Steps: 100
- Batch size: 4
- Response length: 128 tokens
- PPO clip: 0.2
- Value coefficient: 0.5
- Entropy coefficient: 0.01

## 📈 Evaluation

The evaluation compares:
- **Policy Reward**: Average reward from trained reward model
- **Reference Reward**: Baseline reward from reference model
- **KL Divergence**: Distance from reference policy
- **Response Quality**: Manual inspection of generated text

## 🔄 RLHF Pipeline Position

```
Pretraining → SFT (Part 6) → Reward Modeling (Part 7) → PPO (Part 8) → Deployment
```

## 📝 Notes

All imports are LOCAL. This is a simplified, single-GPU implementation of PPO for educational purposes. Production RLHF typically uses distributed training and more sophisticated reward shaping.