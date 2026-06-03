from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from layers.attention import _SelfAttention
from utils.tools import Transpose, get_activation_fn

__all__ = ['TSTEncoderLayer', 'TSTEncoder']


class TSTEncoderLayer(nn.Module):
    """Transformer encoder layer with optional pre-norm and residual attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int = None,
        d_v: int = None,
        d_ff: int = 256,
        norm: str = 'LayerNorm',
        attn_dropout: float = 0.,
        dropout: float = 0.,
        activation: str = 'gelu',
        pre_norm: bool = False,
        store_attn: bool = False,
        res_attention: bool = False,
        causal: bool = True,
        max_seq_len: int = 1024,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.pre_norm = pre_norm
        self.store_attn = store_attn
        self.res_attention = res_attention

        self.self_attn = _SelfAttention(
            d_model,
            n_heads,
            d_k=d_k,
            d_v=d_v,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
            res_attention=res_attention,
            causal=causal,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
        )

        self.dropout_attn = nn.Dropout(dropout)
        if 'batch' in norm.lower():
            self.norm_attn = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
        else:
            self.norm_attn = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            get_activation_fn(activation),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

        self.dropout_ffn = nn.Dropout(dropout)
        if 'batch' in norm.lower():
            self.norm_ffn = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
        else:
            self.norm_ffn = nn.LayerNorm(d_model)

        self.attn = None

    def forward(
        self,
        src: Tensor,
        prev: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Apply attention block then feed-forward block."""

        if self.pre_norm:
            src2 = self.norm_attn(src)
            src2, attn, scores = self.self_attn(
                src2,
                prev=prev,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
            )
        else:
            src2, attn, scores = self.self_attn(
                src,
                prev=prev,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
            )

        if self.store_attn:
            self.attn = attn

        src = src + self.dropout_attn(src2)
        if not self.pre_norm:
            src = self.norm_attn(src)

        if self.pre_norm:
            src2 = self.ff(self.norm_ffn(src))
        else:
            src2 = self.ff(src)

        src = src + self.dropout_ffn(src2)
        if not self.pre_norm:
            src = self.norm_ffn(src)

        if self.res_attention:
            return src, scores
        return src


class TSTEncoder(nn.Module):
    """Stack of TSTEncoderLayer blocks."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int = None,
        d_v: int = None,
        d_ff: int = 256,
        norm: str = 'LayerNorm',
        attn_dropout: float = 0.,
        dropout: float = 0.,
        activation: str = 'gelu',
        pre_norm: bool = False,
        n_layers: int = 2,
        store_attn: bool = False,
        res_attention: bool = False,
        causal: bool = True,
        max_seq_len: int = 1024,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.res_attention = res_attention
        self.layers = nn.ModuleList([
            TSTEncoderLayer(
                d_model,
                n_heads,
                d_k=d_k,
                d_v=d_v,
                d_ff=d_ff,
                norm=norm,
                attn_dropout=attn_dropout,
                dropout=dropout,
                activation=activation,
                pre_norm=pre_norm,
                store_attn=store_attn,
                res_attention=res_attention,
                causal=causal,
                max_seq_len=max_seq_len,
                rope_base=rope_base,
            )
            for _ in range(n_layers)
        ])

    def forward(
        self,
        src: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Apply all encoder layers in sequence."""

        output = src
        scores = None
        if self.res_attention:
            for layer in self.layers:
                output, scores = layer(
                    output,
                    prev=scores,
                    key_padding_mask=key_padding_mask,
                    attn_mask=attn_mask,
                )
        else:
            for layer in self.layers:
                output = layer(
                    output,
                    key_padding_mask=key_padding_mask,
                    attn_mask=attn_mask,
                )
        return output
