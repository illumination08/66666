from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from utils.tools import RotaryPositionEmbedding

__all__ = [
    '_ScaledDotProductAttention',
    '_SelfAttention',
]


class _ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention with optional causal and residual attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        attn_dropout: float = 0.,
        res_attention: bool = False,
        causal: bool = True,
    ):
        super().__init__()
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.res_attention = res_attention
        self.causal = causal
        head_dim = d_model // n_heads
        self.scale = head_dim ** -0.5

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        prev: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """Return attended values, attention weights, and optional residual scores."""

        attn_scores = torch.matmul(q, k) * self.scale
        if prev is not None:
            attn_scores = attn_scores + prev

        if self.causal:
            seq_len = attn_scores.size(-1)
            q_len = attn_scores.size(-2)
            causal_mask = torch.triu(
                torch.ones(q_len, seq_len, device=attn_scores.device, dtype=torch.bool),
                diagonal=1,
            )
            attn_scores = attn_scores.masked_fill(causal_mask, -np.inf)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_scores = attn_scores.masked_fill(attn_mask, -np.inf)
            else:
                attn_scores = attn_scores + attn_mask

        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                -np.inf,
            )

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        output = torch.matmul(attn_weights, v)

        if self.res_attention:
            return output, attn_weights, attn_scores
        return output, attn_weights, None


class _SelfAttention(nn.Module):
    """Multi-head self-attention with RoPE and optional residual attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int = None,
        d_v: int = None,
        attn_dropout: float = 0.,
        proj_dropout: float = 0.,
        qkv_bias: bool = True,
        res_attention: bool = False,
        causal: bool = True,
        max_seq_len: int = 1024,
        rope_base: float = 10000.0,
    ):
        super().__init__()

        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v
        assert d_k % 2 == 0, f'RoPE requires even d_k (head_dim), got {d_k}'

        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.res_attention = res_attention

        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=qkv_bias)
        self.rope = RotaryPositionEmbedding(d_model=d_k, max_seq_len=max_seq_len, base=rope_base)

        self.sdp_attn = _ScaledDotProductAttention(
            d_model=d_model,
            n_heads=n_heads,
            attn_dropout=attn_dropout,
            res_attention=res_attention,
            causal=causal,
        )
        self.to_out = nn.Sequential(
            nn.Linear(n_heads * d_v, d_model),
            nn.Dropout(proj_dropout),
        )

    def forward(
        self,
        Q: Tensor,
        K: Tensor = None,
        V: Tensor = None,
        prev: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """Project Q/K/V, apply RoPE attention, and restore [B, T, C] output."""

        if K is None:
            K = Q
        if V is None:
            V = Q

        batch_size, seq_len, _ = Q.shape
        q = self.W_Q(Q).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_K(K).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_V(V).view(batch_size, seq_len, self.n_heads, self.d_v).transpose(1, 2)

        q, k = self.rope(q, k, seq_len)
        k = k.transpose(-2, -1)

        output, attn_weights, attn_scores = self.sdp_attn(
            q,
            k,
            v,
            prev=prev,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
        )

        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.n_heads * self.d_v)
        output = self.to_out(output)

        if self.res_attention:
            return output, attn_weights, attn_scores
        return output, attn_weights, None
