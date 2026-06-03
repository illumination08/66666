from __future__ import annotations

from typing import List, Tuple

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from utils.tools import get_activation_fn

__all__ = ['InceptionBranch']


class InceptionBranch(nn.Module):
    """Stacked Conv1d branch with causal or centered padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_configs: List[Tuple[int, int]],
        activation: str = 'gelu',
        dropout: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()
        self.kernel_configs = kernel_configs
        self.causal = causal
        layers = []

        current_channels = in_channels
        for idx, (kernel_size, dilation) in enumerate(kernel_configs):
            is_last = idx == len(kernel_configs) - 1
            layers.append(nn.Conv1d(
                current_channels,
                out_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=0,
                bias=True,
            ))
            layers.append(get_activation_fn(activation))
            if not is_last:
                layers.append(nn.Dropout(dropout))
            current_channels = out_channels

        self.layers = nn.ModuleList(layers)
        self.padding_sizes = []
        for kernel_size, dilation in kernel_configs:
            total_padding = (kernel_size - 1) * dilation
            if causal:
                self.padding_sizes.append((total_padding, 0))
            else:
                left_pad = total_padding // 2
                self.padding_sizes.append((left_pad, total_padding - left_pad))

    def get_receptive_field(self) -> int:
        """Return the temporal receptive field covered by the convolution stack."""

        receptive_field = 1
        for kernel_size, dilation in self.kernel_configs:
            receptive_field += (kernel_size - 1) * dilation
        return receptive_field

    def forward(self, x: Tensor) -> Tensor:
        """Apply Conv1d layers to [B, T, C] and return the same layout."""

        x = x.transpose(1, 2)
        pad_idx = 0
        for layer in self.layers:
            if isinstance(layer, nn.Conv1d):
                left_pad, right_pad = self.padding_sizes[pad_idx]
                if left_pad > 0 or right_pad > 0:
                    x = F.pad(x, (left_pad, right_pad), mode='replicate')
                pad_idx += 1
            x = layer(x)
        return x.transpose(1, 2)
