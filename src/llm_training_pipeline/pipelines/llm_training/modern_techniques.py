"""Modern Transformer Techniques Implementation.

This module implements modern transformer optimizations including:
- RMSNorm (Root Mean Square Normalization)
- RoPE (Rotary Position Embedding) 
- SwiGLU (Swish-Gated Linear Unit)
- Grouped Query Attention (GQA)
- KV Caching for efficient inference
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


# =============================================================================
# RMS NORMALIZATION
# =============================================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


# =============================================================================
# ROTARY POSITION EMBEDDING (RoPE)
# =============================================================================

class RoPECache:
    """Precomputed RoPE (Rotary Position Embedding) cache."""
    
    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Precompute frequency tensor
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
    
    def register_buffer(self, name: str, tensor: torch.Tensor, persistent: bool = True):
        """Register buffer (for compatibility)."""
        setattr(self, name, tensor)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embedding to query and key tensors."""
    
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)
    
    xq_out = (xq * cos) + (rotate_half(xq) * sin)
    xk_out = (xk * cos) + (rotate_half(xk) * sin)
    return xq_out, xk_out


# =============================================================================
# SWIGLU ACTIVATION
# =============================================================================

class SwiGLU(nn.Module):
    """SwiGLU feedforward network with Swish activation and gating."""
    
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        hidden_dim = int(2 * mult * dim / 3)
        
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # Gate
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # Down projection
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)  # Up projection
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # SwiGLU: Swish(xW1) ⊙ (xW3) W2
        gate = F.silu(self.w1(x))  # Swish activation
        up = self.w3(x)
        return self.dropout(self.w2(gate * up))


# =============================================================================
# KV CACHE FOR EFFICIENT INFERENCE
# =============================================================================

class KVCache:
    """Key-Value cache for efficient autoregressive generation."""
    
    def __init__(self, max_batch_size: int, max_seq_len: int, n_head: int, head_dim: int, dtype=torch.float16):
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.n_head = n_head
        self.head_dim = head_dim
        
        # Initialize cache tensors
        self.k = torch.zeros(max_batch_size, n_head, max_seq_len, head_dim, dtype=dtype)
        self.v = torch.zeros(max_batch_size, n_head, max_seq_len, head_dim, dtype=dtype)
    
    def update(self, keys: torch.Tensor, values: torch.Tensor, start_pos: int):
        """Update cache with new keys and values."""
        batch_size, n_head, seq_len, head_dim = keys.shape
        
        self.k[:batch_size, :, start_pos:start_pos + seq_len] = keys
        self.v[:batch_size, :, start_pos:start_pos + seq_len] = values
        
        return self.k[:batch_size, :, :start_pos + seq_len], self.v[:batch_size, :, :start_pos + seq_len]
    
    def to(self, device):
        """Move cache to device."""
        self.k = self.k.to(device)
        self.v = self.v.to(device)
        return self


# =============================================================================
# MODERN ATTENTION WITH ALL TECHNIQUES
# =============================================================================

class ModernAttention(nn.Module):
    """Modern causal self-attention with RoPE, GQA, and optional KV caching."""
    
    def __init__(self, 
                 n_embd: int,
                 n_head: int, 
                 dropout: float = 0.0,
                 rope: bool = True,
                 max_pos: int = 4096,
                 sliding_window: Optional[int] = None,
                 attention_sink: int = 0,
                 n_kv_head: Optional[int] = None):
        super().__init__()
        
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_kv_head = n_kv_head if n_kv_head is not None else n_head
        self.dropout = dropout
        self.rope = rope
        self.sliding_window = sliding_window
        self.attention_sink = attention_sink
        
        assert n_embd % n_head == 0
        self.head_dim = n_embd // n_head
        
        # QKV projections
        self.wq = nn.Linear(n_embd, n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(n_embd, self.n_kv_head * self.head_dim, bias=False) 
        self.wv = nn.Linear(n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(n_head * self.head_dim, n_embd, bias=False)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # RoPE cache
        if rope:
            self.rope_cache = RoPECache(self.head_dim, max_pos)
        
        # Causal mask for non-RoPE case
        if not rope:
            self.register_buffer(
                "bias",
                torch.tril(torch.ones(max_pos, max_pos)).view(1, 1, max_pos, max_pos)
            )
    
    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None, start_pos: int = 0):
        batch_size, seq_len, _ = x.shape
        
        # QKV projections
        q = self.wq(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(batch_size, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(batch_size, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        
        # Apply RoPE if enabled
        if self.rope and hasattr(self, 'rope_cache'):
            positions = start_pos + torch.arange(seq_len, device=x.device)
            cos = self.rope_cache.cos_cached[positions]
            sin = self.rope_cache.sin_cached[positions]
            q, k = apply_rotary_emb(q, k, cos, sin)
        
        # Update KV cache if provided
        if kv_cache is not None:
            k, v = kv_cache.update(k, v, start_pos)
        
        # Grouped Query Attention: repeat K,V heads to match Q heads
        if self.n_kv_head != self.n_head:
            k = k.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
            v = v.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
        
        # Attention computation
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply causal mask
        if self.rope:
            # For RoPE, create causal mask on the fly
            mask = torch.triu(torch.ones(seq_len, k.size(-2), device=x.device), diagonal=1).bool()
            scores.masked_fill_(mask, float('-inf'))
        else:
            # Use pre-computed causal mask
            scores = scores.masked_fill(self.bias[:, :, start_pos:start_pos+seq_len, :k.size(-2)] == 0, float('-inf'))
        
        # Apply sliding window attention if specified
        if self.sliding_window is not None:
            # Create sliding window mask
            window_mask = torch.triu(torch.ones(seq_len, k.size(-2), device=x.device), diagonal=-self.sliding_window).bool()
            scores.masked_fill_(window_mask, float('-inf'))
        
        # Attention sink: always attend to first few tokens
        if self.attention_sink > 0 and start_pos > 0:
            scores[:, :, :, :self.attention_sink] = scores[:, :, :, :self.attention_sink].masked_fill(False, 0)
        
        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, v)
        
        # Reshape and project
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        out = self.resid_dropout(self.wo(out))
        
        return out, kv_cache


# =============================================================================
# MODERN TRANSFORMER BLOCK
# =============================================================================

class ModernTransformerBlock(nn.Module):
    """Modern transformer block with RMSNorm, modern attention, and SwiGLU."""
    
    def __init__(self,
                 n_embd: int,
                 n_head: int,
                 dropout: float = 0.0,
                 use_rmsnorm: bool = True,
                 use_swiglu: bool = True,
                 rope: bool = True,
                 max_pos: int = 4096,
                 sliding_window: Optional[int] = None,
                 attention_sink: int = 0,
                 n_kv_head: Optional[int] = None):
        super().__init__()
        
        # Normalization layers
        Norm = RMSNorm if use_rmsnorm else nn.LayerNorm
        self.ln1 = Norm(n_embd)
        self.ln2 = Norm(n_embd)
        
        # Attention
        self.attn = ModernAttention(
            n_embd=n_embd,
            n_head=n_head,
            dropout=dropout,
            rope=rope,
            max_pos=max_pos,
            sliding_window=sliding_window,
            attention_sink=attention_sink,
            n_kv_head=n_kv_head
        )
        
        # Feedforward
        if use_swiglu:
            self.ffn = SwiGLU(n_embd, mult=4, dropout=dropout)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.GELU(),
                nn.Linear(4 * n_embd, n_embd),
                nn.Dropout(dropout)
            )
    
    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None, start_pos: int = 0):
        # Attention with residual connection
        attn_out, kv_cache = self.attn(self.ln1(x), kv_cache=kv_cache, start_pos=start_pos)
        x = x + attn_out
        
        # Feedforward with residual connection  
        x = x + self.ffn(self.ln2(x))
        
        return x, kv_cache


# =============================================================================
# MODERN GPT MODEL
# =============================================================================

class ModernGPT(nn.Module):
    """Modern GPT model with all advanced techniques."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.block_size = config.block_size
        
        # Embeddings
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        # Note: No positional embedding when using RoPE
        if not config.use_rope:
            self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        
        self.drop = nn.Dropout(config.dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            ModernTransformerBlock(
                n_embd=config.n_embd,
                n_head=config.n_head,
                dropout=config.dropout,
                use_rmsnorm=config.use_rmsnorm,
                use_swiglu=config.use_swiglu,
                rope=config.use_rope,
                max_pos=config.max_pos,
                sliding_window=config.sliding_window,
                attention_sink=config.attention_sink,
                n_kv_head=config.n_kv_head
            ) for _ in range(config.n_layer)
        ])
        
        # Final normalization and output head
        Norm = RMSNorm if config.use_rmsnorm else nn.LayerNorm
        self.ln_f = Norm(config.n_embd) if not config.use_rmsnorm else nn.Identity()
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
    
    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None, 
                kv_cache_list: Optional[list] = None, start_pos: int = 0):
        B, T = idx.shape
        assert T <= self.block_size, f"Cannot forward sequence of length {T}, block size is {self.block_size}"
        
        # Token embeddings
        x = self.tok_emb(idx)
        
        # Add positional embeddings if not using RoPE
        if not self.config.use_rope:
            pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
            x = x + self.pos_emb(pos)
        
        x = self.drop(x)
        
        # Transformer blocks with optional KV caching
        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = None if kv_cache_list is None else kv_cache_list[i]
            x, cache = block(x, kv_cache=cache, start_pos=start_pos)
            new_caches.append(cache)
        
        # Final norm and head
        x = self.ln_f(x)
        logits = self.head(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        return logits, loss, new_caches
    
    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 200,
                temperature: float = 1.0, top_k: Optional[int] = 50, 
                top_p: Optional[float] = None, use_cache: bool = True):
        """Generate text with optional KV caching for efficiency."""
        self.eval()
        
        idx = prompt
        kv_caches = [None] * len(self.blocks) if use_cache else None
        
        for _ in range(max_new_tokens):
            # For cached generation, only pass the last token after the first step
            if use_cache and kv_caches[0] is not None:
                idx_cond = idx[:, -1:]
                start_pos = kv_caches[0].k.size(2) if kv_caches[0] else 0
            else:
                idx_cond = idx[:, -self.block_size:] if idx.size(1) > self.block_size else idx
                start_pos = 0
            
            # Forward pass
            logits, _, kv_caches = self(idx_cond, kv_cache_list=kv_caches, start_pos=start_pos)
            logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Apply top-p filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            if temperature == 0.0:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
            else:
                next_token = torch.multinomial(probs, num_samples=1)
            
            idx = torch.cat([idx, next_token], dim=1)
        
        self.train()
        return idx