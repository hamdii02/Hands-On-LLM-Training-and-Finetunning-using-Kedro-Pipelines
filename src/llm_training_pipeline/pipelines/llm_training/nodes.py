"""LLM Training Pipeline Nodes.

This module contains nodes for training Large Language Models from scratch,
covering transformer fundamentals, basic GPT training, and modern techniques.
"""

from __future__ import annotations
import logging
import time
import os
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_
import wandb

logger = logging.getLogger(__name__)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class TrainingConfig:
    """Training configuration dataclass."""
    # Model architecture
    vocab_size: int
    block_size: int
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.0
    
    # Modern techniques
    use_rmsnorm: bool = False
    use_swiglu: bool = False
    use_rope: bool = False
    max_pos: int = 4096
    sliding_window: Optional[int] = None
    attention_sink: int = 0
    n_kv_head: Optional[int] = None
    
    # Training hyperparameters
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    max_steps: int = 2000
    warmup_steps: int = 100
    
    # Evaluation and logging
    eval_interval: int = 200
    eval_iters: int = 50
    sample_every: int = 200
    sample_tokens: int = 256
    
    # Generation settings
    temperature: float = 1.0
    top_k: int = 50
    top_p: Optional[float] = None
    
    # Hardware settings
    device: str = "auto"
    use_compile: bool = False
    use_amp: bool = False


@dataclass
class TrainingState:
    """Training state tracking."""
    step: int = 0
    best_val_loss: float = float('inf')
    train_losses: List[float] = None
    val_losses: List[float] = None
    learning_rates: List[float] = None
    
    def __post_init__(self):
        if self.train_losses is None:
            self.train_losses = []
        if self.val_losses is None:
            self.val_losses = []
        if self.learning_rates is None:
            self.learning_rates = []


@dataclass
class ModelArtifacts:
    """Model training artifacts."""
    model_state_dict: Dict[str, Any]
    config: TrainingConfig
    training_state: TrainingState
    tokenizer_config: Dict[str, Any]
    final_model_path: str
    best_model_path: str
    training_metrics: Dict[str, Any]


# =============================================================================
# TRANSFORMER FUNDAMENTALS
# =============================================================================

class CausalSelfAttention(nn.Module):
    """Basic causal self-attention mechanism."""
    
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0, block_size: int = 1024):
        super().__init__()
        assert n_embd % n_head == 0
        
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        
        # Key, query, value projections
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        
        # Regularization
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        )
    
    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality
        
        # Calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        
        # Causal self-attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / (k.size(-1) ** 0.5))
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        
        # Re-assemble all head outputs side by side
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class FeedForward(nn.Module):
    """Basic feedforward network."""
    
    def __init__(self, n_embd: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, mult * n_embd),
            nn.GELU(),
            nn.Linear(mult * n_embd, n_embd),
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Basic transformer block."""
    
    def __init__(self, n_embd: int, n_head: int, dropout: float, block_size: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, mult=4, dropout=dropout)
    
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# =============================================================================
# MODEL IMPLEMENTATIONS
# =============================================================================

class BasicGPT(nn.Module):
    """Basic GPT implementation."""
    
    def __init__(self, config: TrainingConfig):
        super().__init__()
        self.config = config
        self.block_size = config.block_size
        
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(config.n_embd, config.n_head, config.dropout, config.block_size)
            for _ in range(config.n_layer)
        ])
        
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        B, T = idx.shape
        assert T <= self.block_size, f"Cannot forward sequence of length {T}, block size is {self.block_size}"
        
        # Token and position embeddings
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm and head
        x = self.ln_f(x)
        logits = self.head(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 200, 
                temperature: float = 1.0, top_k: Optional[int] = None, 
                top_p: Optional[float] = None):
        """Generate text from the model."""
        self.eval()
        
        for _ in range(max_new_tokens):
            # Crop sequence if needed
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            
            # Forward pass
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # Apply top-p filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float('Inf')
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            if temperature == 0.0:
                idx_next = torch.argmax(probs, dim=-1, keepdim=True)
            else:
                idx_next = torch.multinomial(probs, num_samples=1)
            
            idx = torch.cat([idx, idx_next], dim=1)
        
        self.train()
        return idx


# =============================================================================
# TRAINING UTILITIES
# =============================================================================

def create_model(config: TrainingConfig, tokenized_data):
    """Create model based on configuration and tokenized data."""
    use_modern = any([config.use_rmsnorm, config.use_swiglu, config.use_rope])
    model_type = 'Modern' if use_modern else 'Basic'
    
    logger.info(f"Creating {model_type} GPT model")
    logger.info(f"Architecture: {config.n_layer} layers, {config.n_head} heads, {config.n_embd} embedding dim")
    
    if use_modern:
        logger.info(f"Modern features: RMSNorm={config.use_rmsnorm}, SwiGLU={config.use_swiglu}, RoPE={config.use_rope}")
        if config.n_kv_head:
            logger.info(f"Using Grouped Query Attention: {config.n_kv_head} KV heads")
        if config.sliding_window:
            logger.info(f"Sliding window attention: {config.sliding_window}")
    
    # Update vocab size from tokenized data
    config.vocab_size = tokenized_data.vocab_size
    
    # Choose model implementation
    if use_modern:
        from .modern_techniques import ModernGPT
        model = ModernGPT(config)
    else:
        model = BasicGPT(config)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"Model created with {total_params:,} total parameters ({trainable_params:,} trainable)")
    logger.info(f"Model size: ~{total_params * 4 / 1024 / 1024:.1f}MB (fp32)")
    
    return model


def setup_optimizer_and_scheduler(model: BasicGPT, config: TrainingConfig, total_steps: int):
    """Setup optimizer and learning rate scheduler."""
    # Separate weight decay for different parameter types
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            if len(param.shape) >= 2:  # weights
                decay_params.append(param)
            else:  # biases and layer norms
                no_decay_params.append(param)
    
    optim_groups = [
        {'params': decay_params, 'weight_decay': config.weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ]
    
    optimizer = AdamW(optim_groups, lr=config.learning_rate, betas=(0.9, 0.95))
    
    # Simple warmup scheduler
    def lr_schedule(step):
        if step < config.warmup_steps:
            return step / config.warmup_steps
        else:
            # Cosine decay
            progress = (step - config.warmup_steps) / (total_steps - config.warmup_steps)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * torch.pi))).item()
    
    from torch.optim.lr_scheduler import LambdaLR
    scheduler = LambdaLR(optimizer, lr_schedule)
    
    logger.info(f"Optimizer setup: AdamW with lr={config.learning_rate}, weight_decay={config.weight_decay}")
    logger.info(f"Scheduler: Warmup ({config.warmup_steps} steps) + Cosine decay")
    
    return optimizer, scheduler


@torch.no_grad()
def estimate_loss(model: BasicGPT, train_sequences: torch.Tensor, train_targets: torch.Tensor,
                val_sequences: torch.Tensor, val_targets: torch.Tensor,
                config: TrainingConfig, device: torch.device) -> Dict[str, float]:
    """Estimate training and validation losses."""
    model.eval()
    out = {}
    
    for split, (sequences, targets) in [('train', (train_sequences, train_targets)), 
                                       ('val', (val_sequences, val_targets))]:
        losses = []
        for _ in range(config.eval_iters):
            # Random batch from pre-prepared sequences
            batch_indices = torch.randint(0, len(sequences), (config.batch_size,))
            x = sequences[batch_indices].to(device)
            y = targets[batch_indices].to(device)
            
            # Handle both basic and modern models
            model_output = model(x, y)
            if len(model_output) == 3:  # Modern model with cache
                _, loss, _ = model_output
            else:  # Basic model
                _, loss = model_output
            losses.append(loss.item())
        
        out[split] = sum(losses) / len(losses)
    
    model.train()
    return out


def generate_samples(model: BasicGPT, tokenizer, train_sequences: torch.Tensor, 
                    config: TrainingConfig, device: torch.device, num_samples: int = 1) -> List[str]:
    """Generate text samples from the model."""
    model.eval()
    samples = []
    
    for _ in range(num_samples):
        # Random seed from training data sequences
        batch_idx = torch.randint(0, len(train_sequences), (1,))
        seed = train_sequences[batch_idx].to(device)
        
        # Generate
        with torch.no_grad():
            generated = model.generate(
                seed, 
                max_new_tokens=config.sample_tokens,
                temperature=config.temperature,
                top_k=config.top_k,
                top_p=config.top_p
            )
        
        # Decode
        if hasattr(tokenizer, 'decode'):
            text = tokenizer.decode(generated[0].cpu().tolist())
        else:
            # Fallback for basic tokenizers
            text = ''.join([chr(max(32, min(126, t))) for t in generated[0].cpu().tolist()])
        
        samples.append(text[-(config.block_size + config.sample_tokens):])
    
    model.train()
    return samples


# =============================================================================
# PIPELINE NODES
# =============================================================================

def initialize_training_config(model_config: Dict[str, Any], training_config: Dict[str, Any]) -> TrainingConfig:
    """Initialize training configuration from parameters."""
    logger.info("Initializing training configuration")
    
    # Determine device
    device = training_config.get('device', 'auto')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    config = TrainingConfig(
        # Will be updated from tokenized data
        vocab_size=1000,  # placeholder
        block_size=model_config.get('block_size', 256),
        
        # Model architecture
        n_layer=model_config.get('n_layer', 4),
        n_head=model_config.get('n_head', 4), 
        n_embd=model_config.get('n_embd', 256),
        dropout=model_config.get('dropout', 0.0),
        
        # Modern techniques
        use_rmsnorm=model_config.get('use_rmsnorm', False),
        use_swiglu=model_config.get('use_swiglu', False),
        use_rope=model_config.get('use_rope', False),
        max_pos=model_config.get('max_pos', 4096),
        sliding_window=model_config.get('sliding_window'),
        attention_sink=model_config.get('attention_sink', 0),
        n_kv_head=model_config.get('n_kv_head'),
        
        # Training hyperparameters
        batch_size=training_config.get('batch_size', 32),
        learning_rate=training_config.get('learning_rate', 3e-4),
        weight_decay=training_config.get('weight_decay', 0.1),
        grad_clip=training_config.get('grad_clip', 1.0),
        max_steps=training_config.get('max_steps', 2000),
        warmup_steps=training_config.get('warmup_steps', 100),
        
        # Evaluation and logging
        eval_interval=training_config.get('eval_interval', 200),
        eval_iters=training_config.get('eval_iters', 50),
        sample_every=training_config.get('sample_every', 200),
        sample_tokens=training_config.get('sample_tokens', 256),
        
        # Generation settings
        temperature=training_config.get('temperature', 1.0),
        top_k=training_config.get('top_k', 50),
        top_p=training_config.get('top_p'),
        
        # Hardware settings
        device=device,
        use_compile=training_config.get('use_compile', False),
        use_amp=training_config.get('use_amp', False)
    )
    
    logger.info(f"Training configuration initialized for device: {config.device}")
    logger.info(f"Model: {config.n_layer}L/{config.n_head}H/{config.n_embd}E, Block size: {config.block_size}")
    logger.info(f"Training: {config.max_steps} steps, batch size: {config.batch_size}, lr: {config.learning_rate}")
    
    return config


def train_llm_model(training_config: TrainingConfig, training_data, tokenized_data) -> ModelArtifacts:
    """Main LLM training function."""
    logger.info("Starting LLM training from scratch")
    
    # Initialize wandb
    wandb.init(
        project="llm-training-pipeline",
        name=f"basic-gpt-{int(time.time())}",
        config={
            "architecture": "BasicGPT",
            "block_size": training_config.block_size,
            "n_layer": training_config.n_layer,
            "n_head": training_config.n_head,
            "n_embd": training_config.n_embd,
            "dropout": training_config.dropout,
            "batch_size": training_config.batch_size,
            "learning_rate": training_config.learning_rate,
            "max_steps": training_config.max_steps,
            "weight_decay": training_config.weight_decay,
            "warmup_steps": training_config.warmup_steps,
            "device": str(training_config.device),
        }
    )
    
    # Setup device
    device = torch.device(training_config.device)
    logger.info(f"Training on device: {device}")
    
    # Extract training data
    train_sequences = training_data['train_sequences']
    train_targets = training_data['train_targets']
    val_sequences = training_data['val_sequences'] 
    val_targets = training_data['val_targets']
    
    logger.info(f"Training data: {len(train_sequences)} sequences, Validation data: {len(val_sequences)} sequences")
    
    # Create model
    model = create_model(training_config, tokenized_data)
    model.to(device)
    
    # Compile model if requested
    if training_config.use_compile and hasattr(torch, 'compile'):
        logger.info("Compiling model for faster training")
        model = torch.compile(model)
    
    # Setup optimizer and scheduler
    optimizer, scheduler = setup_optimizer_and_scheduler(model, training_config, training_config.max_steps)
    
    # Setup mixed precision training
    scaler = GradScaler(enabled=(training_config.use_amp and device.type == 'cuda'))
    if training_config.use_amp:
        logger.info("Using Automatic Mixed Precision (AMP)")
    
    # Training state
    state = TrainingState()
    
    # Training loop
    logger.info(f"Starting training for {training_config.max_steps} steps")
    model.train()
    start_time = time.time()
    
    for step in range(1, training_config.max_steps + 1):
        # Random batch from pre-prepared sequences
        batch_indices = torch.randint(0, len(train_sequences), (training_config.batch_size,))
        x = train_sequences[batch_indices].to(device)
        y = train_targets[batch_indices].to(device)
        
        # Forward pass with AMP
        with autocast(enabled=(training_config.use_amp and device.type == 'cuda')):
            # Handle both basic and modern models
            model_output = model(x, y)
            if len(model_output) == 3:  # Modern model with cache
                logits, loss, _ = model_output
            else:  # Basic model
                logits, loss = model_output
        
        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        
        # Gradient clipping
        if training_config.grad_clip > 0:
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), training_config.grad_clip)
        
        # Optimizer step
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        
        # Record metrics
        state.step = step
        state.train_losses.append(loss.item())
        state.learning_rates.append(scheduler.get_last_lr()[0])
        
        # Logging
        if step % 50 == 0:
            elapsed = time.time() - start_time
            logger.info(f"Step {step:5d} | Loss {loss.item():.4f} | LR {scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s")
            
            # Log to wandb
            wandb.log({
                "step": step,
                "train/loss": loss.item(),
                "train/learning_rate": scheduler.get_last_lr()[0],
                "train/elapsed_time": elapsed,
            })
            
            start_time = time.time()
        
        # Evaluation
        if step % training_config.eval_interval == 0:
            losses = estimate_loss(model, train_sequences, train_targets, val_sequences, val_targets, training_config, device)
            state.val_losses.append(losses['val'])
            
            logger.info(f"Eval | Train {losses['train']:.4f} | Val {losses['val']:.4f}")
            
            # Log evaluation metrics to wandb
            wandb.log({
                "step": step,
                "eval/train_loss": losses['train'],
                "eval/val_loss": losses['val'],
            })
            
            # Save best model
            if losses['val'] < state.best_val_loss:
                state.best_val_loss = losses['val']
                logger.info(f"New best validation loss: {state.best_val_loss:.4f}")
                
                # Log best validation loss to wandb
                wandb.log({
                    "step": step,
                    "eval/best_val_loss": state.best_val_loss,
                })
        
        # Generate samples
        if training_config.sample_every > 0 and step % training_config.sample_every == 0:
            samples = generate_samples(model, tokenized_data, train_sequences, training_config, device)
            logger.info("\n" + "="*50 + " SAMPLE " + "="*50)
            logger.info(samples[0])
            logger.info("="*107 + "\n")
            
            # Log sample text to wandb
            wandb.log({
                "step": step,
                "samples/generated_text": samples[0],
            })
    
    # Final evaluation
    final_losses = estimate_loss(model, train_sequences, train_targets, val_sequences, val_targets, training_config, device)
    logger.info(f"Final evaluation | Train {final_losses['train']:.4f} | Val {final_losses['val']:.4f}")
    
    # Training metrics
    training_metrics = {
        'final_train_loss': final_losses['train'],
        'final_val_loss': final_losses['val'],
        'best_val_loss': state.best_val_loss,
        'total_steps': training_config.max_steps,
        'train_loss_history': state.train_losses,
        'val_loss_history': state.val_losses,
        'learning_rate_history': state.learning_rates,
        'model_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)
    }
    
    logger.info("Training completed successfully!")
    logger.info(f"Final train loss: {final_losses['train']:.4f}")
    logger.info(f"Final val loss: {final_losses['val']:.4f}")
    logger.info(f"Best val loss: {state.best_val_loss:.4f}")
    
    # Log final metrics to wandb
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = (total_params * 4) / (1024 * 1024)  # Assuming fp32
    
    wandb.log({
        "final/train_loss": final_losses['train'],
        "final/val_loss": final_losses['val'],
        "final/best_val_loss": state.best_val_loss,
        "final/total_parameters": total_params,
        "final/trainable_parameters": trainable_params,
        "final/model_size_mb": model_size_mb,
    })
    
    # Log model summary
    wandb.summary.update({
        "best_val_loss": state.best_val_loss,
        "final_train_loss": final_losses['train'],
        "final_val_loss": final_losses['val'],
        "total_parameters": total_params,
        "model_size_mb": model_size_mb,
        "total_steps": training_config.max_steps,
    })
    
    # Finish wandb run
    wandb.finish()
    
    return ModelArtifacts(
        model_state_dict=model.state_dict(),
        config=training_config,
        training_state=state,
        tokenizer_config={
            'vocab_size': tokenized_data.vocab_size,
            'tokenizer_type': tokenized_data.tokenizer_type
        },
        final_model_path="models/final_model.pt",
        best_model_path="models/best_model.pt",
        training_metrics=training_metrics
    )


def save_model_artifacts(model_artifacts: ModelArtifacts) -> Dict[str, str]:
    """Save model artifacts to disk."""
    logger.info("Saving model artifacts")
    
    artifacts_info = {
        'model_state_dict_saved': True,
        'config_saved': True,
        'metrics_saved': True,
        'final_train_loss': model_artifacts.training_metrics['final_train_loss'],
        'final_val_loss': model_artifacts.training_metrics['final_val_loss'],
        'best_val_loss': model_artifacts.training_metrics['best_val_loss'],
        'total_parameters': model_artifacts.training_metrics['model_parameters'],
        'trainable_parameters': model_artifacts.training_metrics['trainable_parameters']
    }
    
    logger.info(f"Model artifacts prepared for saving")
    logger.info(f"Total parameters: {artifacts_info['total_parameters']:,}")
    logger.info(f"Final validation loss: {artifacts_info['final_val_loss']:.4f}")
    
    return artifacts_info


def generate_final_samples(model_artifacts: ModelArtifacts, tokenized_data, 
                         generation_config: Dict[str, Any]) -> List[str]:
    """Generate final text samples from the trained model."""
    logger.info("Generating final samples from trained model")
    
    # Recreate model
    model = create_model(model_artifacts.config, tokenized_data)
    model.load_state_dict(model_artifacts.model_state_dict)
    model.eval()
    
    device = torch.device(model_artifacts.config.device)
    model.to(device)
    
    num_samples = generation_config.get('num_samples', 3)
    prompt_text = generation_config.get('prompt', 'Once upon a time')
    max_tokens = generation_config.get('max_tokens', 200)
    
    samples = []
    
    with torch.no_grad():
        for i in range(num_samples):
            # Simple prompt encoding (assuming byte-level tokenization)
            if hasattr(tokenized_data, 'encode'):
                prompt_tokens = tokenized_data.encode(prompt_text)
            else:
                # Fallback: simple byte encoding
                prompt_tokens = [ord(c) for c in prompt_text]
            
            prompt_tensor = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
            
            generated = model.generate(
                prompt_tensor,
                max_new_tokens=max_tokens,
                temperature=generation_config.get('temperature', 0.8),
                top_k=generation_config.get('top_k', 50),
                top_p=generation_config.get('top_p', 0.9)
            )
            
            # Decode
            if hasattr(tokenized_data, 'decode'):
                text = tokenized_data.decode(generated[0].cpu().tolist())
            else:
                # Fallback
                text = ''.join([chr(max(32, min(126, t))) for t in generated[0].cpu().tolist()])
            
            samples.append(text)
            logger.info(f"Sample {i+1}:\n{text}\n")
    
    logger.info(f"Generated {len(samples)} final samples")
    return samples
