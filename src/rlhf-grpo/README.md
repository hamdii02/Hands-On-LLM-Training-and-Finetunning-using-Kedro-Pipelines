# Part 9: RLHF with GRPO

This part implements Reinforcement Learning from Human Feedback (RLHF) using Group Relative Policy Optimization (GRPO), an alternative to PPO that uses group-based comparisons for policy updates.

## 📁 Contents

### Core GRPO Components
- **`policy.py`** - Policy model = SFT language model + value head (shared with PPO)
- **`rollout.py`** - Prompt formatting, sampling, log probabilities/KL utilities  
- **`grpo_loss.py`** - Group Relative Policy Optimization loss
- **`train_grpo.py`** - Single-GPU GRPO training loop
- **`eval_ppo.py`** - Evaluation using same metrics as PPO (shared)

### Tests
- **`tests/test_grpo_loss.py`** - GRPO loss computation tests

## 🚀 Quick Start

```bash
cd 09-rlhf-grpo

# Run unit tests  
python orchestrator.py

# Run tests + GRPO demo (requires SFT + RM checkpoints)
python orchestrator.py --demo
```

**Prerequisites**: Requires checkpoints from:
- Part 6 (SFT model): `../06-supervised-fine-tuning/runs/sft-demo/model_last.pt`
- Part 7 (Reward model): `../07-reward-modeling/runs/rm-demo/model_last.pt`  
- Part 4 (BPE tokenizer): `../04-production-training/runs/part4-demo/tokenizer`

## 🎯 Learning Objectives

- **GRPO Algorithm**: Group-based policy optimization as alternative to PPO
- **Relative Comparisons**: Using group rankings instead of absolute rewards
- **Group Sampling**: Generating multiple responses per prompt for comparison
- **Simplified Training**: Potentially more stable than PPO in some settings

## ⚙️ GRPO vs PPO

### Key Differences

**PPO (Part 8)**:
- Uses clipped policy gradient with advantage estimation
- Requires value function training
- Individual response optimization

**GRPO (Part 9)**:  
- Uses group relative optimization
- Compares responses within groups
- Potentially simpler and more stable

### GRPO Algorithm

1. **Group Generation**: Sample multiple responses per prompt (group_size = 4)
2. **Group Ranking**: Rank responses within each group using reward model  
3. **Relative Loss**: Optimize policy to prefer higher-ranked responses
4. **No Value Function**: Simpler training without critic network

## 📊 Configuration

Default training parameters:
- Group size: 4 responses per prompt
- Steps: 200  
- Batch prompts: 4
- Response length: 128 tokens
- Learning rate: 5e-6

## 🎯 Advantages of GRPO

- **Simpler Implementation**: No value function required
- **Relative Optimization**: Focus on relative quality rather than absolute rewards
- **Stable Training**: Potentially more stable than PPO
- **Group Efficiency**: Natural batching of comparisons

## 📈 Evaluation  

Uses same evaluation as PPO:
- **Policy Reward**: Average reward from trained reward model
- **Reference Comparison**: Performance vs reference model
- **Response Quality**: Generated text inspection

## 🔄 Alternative RLHF Path

```
Pretraining → SFT (Part 6) → Reward Modeling (Part 7) → GRPO (Part 9) → Deployment
                                                      ↳ PPO (Part 8)
```

Both PPO and GRPO are viable approaches for the final RLHF step.

## 📝 Notes

All imports are LOCAL. GRPO is a newer alternative to PPO that may offer simpler implementation and training dynamics. This educational implementation demonstrates the core concepts on a single GPU.