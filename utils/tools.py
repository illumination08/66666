from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor

__all__ = [
    'Transpose',
    'get_activation_fn',
    'RotaryPositionEmbedding',
    'create_patches',
    'inverse_patches',
]


class Transpose(nn.Module):
    """Small module wrapper for Tensor.transpose, useful inside nn.Sequential."""

    def __init__(self, *dims, contiguous: bool = False):
        super().__init__()
        self.dims = dims
        self.contiguous = contiguous

    def forward(self, x: Tensor) -> Tensor:
        x = x.transpose(*self.dims)
        return x.contiguous() if self.contiguous else x


def get_activation_fn(activation):
    """Return an activation module from a string or module factory."""

    if callable(activation):
        return activation()

    activation_lower = activation.lower()
    if activation_lower == 'relu':
        return nn.ReLU()
    if activation_lower == 'leakyrelu':
        return nn.LeakyReLU(negative_slope=0.01)
    if activation_lower == 'gelu':
        return nn.GELU()
    if activation_lower in {'silu', 'swish'}:
        return nn.SiLU()
    if activation_lower == 'elu':
        return nn.ELU()
    if activation_lower == 'tanh':
        return nn.Tanh()
    if activation_lower == 'sigmoid':
        return nn.Sigmoid()
    raise ValueError(
        f'{activation} is not available. '
        f'Use "relu", "leakyrelu", "gelu", "silu", "elu", "tanh", "sigmoid", or a callable.'
    )


class RotaryPositionEmbedding(nn.Module):
    """Apply RoPE to query/key tensors shaped [B, heads, T, C]."""

    def __init__(self, d_model: int, max_seq_len: int = 1024, base: float = 10000.0):
        super().__init__()
        assert d_model % 2 == 0, f'RoPE requires even d_model, got {d_model}'

        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.base = base

        dtype = torch.get_default_dtype()
        inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2, dtype=dtype) / d_model))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        """Precompute sine/cosine tables up to seq_len."""

        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer('cos_cached', emb.cos().unsqueeze(0).unsqueeze(0), persistent=False)
        self.register_buffer('sin_cached', emb.sin().unsqueeze(0).unsqueeze(0), persistent=False)

    def _rotate_half(self, x: Tensor) -> Tensor:
        """Rotate the last dimension by swapping feature halves."""

        x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q: Tensor, k: Tensor, seq_len: int = None) -> Tuple[Tensor, Tensor]:
        """Apply cached rotary embeddings to query and key tensors."""

        if seq_len is None:
            seq_len = q.shape[2]
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
            self.max_seq_len = seq_len

        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]

        q_embed = (q * cos) + (self._rotate_half(q) * sin)
        k_embed = (k * cos) + (self._rotate_half(k) * sin)
        return q_embed, k_embed


def create_patches(x: torch.Tensor, patch_len: int, stride: int) -> torch.Tensor:
    """Split [B, T, C] sequences into overlapping [B, N, patch_len, C] patches."""

    x_transposed = x.permute(0, 2, 1)
    patches = x_transposed.unfold(dimension=2, size=patch_len, step=stride)
    return patches.permute(0, 2, 3, 1)


def inverse_patches(patches: torch.Tensor, seq_len: int, stride: int) -> torch.Tensor:
    """Restore patches to [B, T, C], averaging overlapped positions."""

    batch_size, num_patches, patch_len, channels = patches.shape
    output = torch.zeros(batch_size, seq_len, channels, device=patches.device, dtype=patches.dtype)
    counts = torch.zeros(batch_size, seq_len, channels, device=patches.device, dtype=patches.dtype)

    for patch_idx in range(num_patches):
        start_idx = patch_idx * stride
        end_idx = start_idx + patch_len
        if end_idx <= seq_len:
            output[:, start_idx:end_idx, :] += patches[:, patch_idx, :, :]
            counts[:, start_idx:end_idx, :] += 1
        else:
            valid_len = seq_len - start_idx
            output[:, start_idx:seq_len, :] += patches[:, patch_idx, :valid_len, :]
            counts[:, start_idx:seq_len, :] += 1

    counts = torch.clamp(counts, min=1.0)
    return output / counts
