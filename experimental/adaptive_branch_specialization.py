from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from utils.tools import get_activation_fn

__all__ = ['AdaptiveBranchSpecialization']


class AdaptiveGate(nn.Module):
    def __init__(
        self,
        *,
        v_hidden_dim: int,
        gate_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(v_hidden_dim, gate_dim)
        self.value_proj = nn.Sequential(
            nn.Linear(v_hidden_dim, gate_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.inject_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, v_hidden: Tensor) -> Tensor:
        gate = torch.sigmoid(self.gate_proj(v_hidden))
        value = self.value_proj(v_hidden)
        return gate * value * self.inject_scale


class AdaptiveBranchSpecialization(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        u_hidden_dim: int,
        v_hidden_dim: int,
        gate_dim: int = 16,
        fc_dim: int = 32,
        n_dof: int = 1,
        n_layers: int = 1,
        dropout: float = 0.1,
        activation: str = 'gelu',
        use_residual: bool = True,
        use_layer_norm: bool = True,
        return_features: bool = False,
    ) -> None:
        super().__init__()
        self.use_residual = bool(use_residual)
        self.use_layer_norm = bool(use_layer_norm)
        self.return_features = bool(return_features)
        self.gate_dim = int(gate_dim)

        self.adaptive_gate = AdaptiveGate(
            v_hidden_dim=int(v_hidden_dim),
            gate_dim=self.gate_dim,
            dropout=float(dropout),
        )

        self.lstm = nn.LSTM(
            input_size=int(input_dim) + self.gate_dim,
            hidden_size=int(u_hidden_dim),
            num_layers=int(n_layers),
            batch_first=True,
            dropout=dropout if int(n_layers) > 1 else 0.0,
        )
        if self.use_residual:
            self.input_proj = nn.Linear(int(input_dim), int(u_hidden_dim))
        if self.use_layer_norm:
            self.layer_norm = nn.LayerNorm(int(u_hidden_dim))

        if not self.return_features:
            self.fc = nn.Sequential(
                nn.Linear(int(u_hidden_dim), int(fc_dim)),
                get_activation_fn(activation),
                nn.Dropout(dropout),
                nn.Linear(int(fc_dim), int(n_dof)),
            )

    def forward(
        self,
        x: Tensor,
        v_hidden_states: Optional[Tensor] = None,
        inject_features: Optional[Tensor] = None,
    ) -> Tensor:
        batch_size, steps, _ = x.shape
        if inject_features is None:
            if v_hidden_states is None:
                inject_features = torch.zeros(
                    batch_size,
                    steps,
                    self.gate_dim,
                    device=x.device,
                    dtype=x.dtype,
                )
            else:
                inject_features = self.adaptive_gate(v_hidden_states)

        rnn_input = torch.cat([x, inject_features], dim=-1)
        rnn_out, _ = self.lstm(rnn_input)
        if self.use_residual:
            rnn_out = rnn_out + self.input_proj(x)
        if self.use_layer_norm:
            rnn_out = self.layer_norm(rnn_out)
        if self.return_features:
            return rnn_out
        return self.fc(rnn_out)
