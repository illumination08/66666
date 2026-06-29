from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from layers.transformer import TSTEncoder
from utils.tools import create_patches, get_activation_fn, inverse_patches


def _compute_padded_len(length: int, patch_len: int, stride: int) -> int:
    """Return the shortest length that can be fully covered by patches."""

    if length <= patch_len:
        return patch_len
    remainder = (length - patch_len) % stride
    pad_len = (stride - remainder) % stride
    return length + pad_len


def _pad_for_patch(x: Tensor, patch_len: int, stride: int) -> tuple[Tensor, int]:
    """Replicate-pad a sequence before patch extraction and keep original length."""

    _, seq_len, _ = x.shape
    padded_len = _compute_padded_len(seq_len, patch_len, stride)
    pad_len = padded_len - seq_len
    if pad_len <= 0:
        return x, seq_len
    x_padded = F.pad(x.transpose(1, 2), (0, pad_len), mode='replicate').transpose(1, 2)
    return x_padded, seq_len


def _build_ffn(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    dropout: float,
    activation: str,
) -> nn.Sequential:
    """Build the two-linear-layer response head."""

    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, hidden_dim),
        get_activation_fn(activation),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


class EventEncoder(nn.Module):
    """Encode ground acceleration into local, patch-global, and raw features."""

    def __init__(
        self,
        *,
        local_dim: int = 8,
        global_dim: int = 8,
        raw_dim: int = 4,
        conv_hidden: int = 32,
        patch_len: int = 16,
        stride: int = 8,
        transformer_model_dim: int = 64,
        transformer_heads: int = 4,
        transformer_layers: int = 1,
        transformer_ff_dim: int = 128,
        dropout: float = 0.1,
        activation: str = 'gelu',
    ) -> None:
        super().__init__()
        self.local_dim = int(local_dim)
        self.global_dim = int(global_dim)
        self.raw_dim = int(raw_dim)
        self.patch_len = int(patch_len)
        self.stride = int(stride)

        self.short_branch = nn.ModuleList([
            nn.Conv1d(1, conv_hidden, kernel_size=3),
            nn.Conv1d(conv_hidden, conv_hidden, kernel_size=3),
        ])
        self.short_pads = [2, 2]

        self.mid_branch = nn.ModuleList([
            nn.Conv1d(1, conv_hidden, kernel_size=5),
            nn.Conv1d(conv_hidden, conv_hidden, kernel_size=5),
        ])
        self.mid_pads = [4, 4]

        self.long_branch = nn.ModuleList([
            nn.Conv1d(1, conv_hidden, kernel_size=7),
            nn.Conv1d(conv_hidden, conv_hidden, kernel_size=7, dilation=2),
        ])
        self.long_pads = [6, 12]

        self.local_act = get_activation_fn(activation)
        self.local_proj = nn.Sequential(
            nn.LayerNorm(conv_hidden * 3),
            nn.Linear(conv_hidden * 3, self.local_dim),
        )

        self.global_token_dim = 4
        patch_input_dim = self.patch_len * self.global_token_dim
        self.global_in_proj = nn.Linear(1, self.global_token_dim)
        self.patch_embed = nn.Linear(patch_input_dim, transformer_model_dim)
        self.patch_transformer = TSTEncoder(
            d_model=transformer_model_dim,
            n_heads=transformer_heads,
            d_ff=transformer_ff_dim,
            dropout=dropout,
            attn_dropout=0.0,
            activation=activation,
            n_layers=transformer_layers,
            res_attention=False,
            causal=True,
            max_seq_len=4096,
        )
        self.patch_out_proj = nn.Linear(transformer_model_dim, self.patch_len * self.global_dim)

        self.raw_proj = nn.Identity() if self.raw_dim == 1 else nn.Linear(1, self.raw_dim)
        self.output_norm = nn.LayerNorm(self.local_dim + self.global_dim + self.raw_dim)

    def _run_causal_branch(
        self,
        x: Tensor,
        convs: nn.ModuleList,
        pads: Sequence[int],
    ) -> Tensor:
        """Apply one local causal convolution stack."""

        for conv, pad in zip(convs, pads):
            x = F.pad(x, (pad, 0))
            x = self.local_act(conv(x))
        return x

    def _encode_local(self, ag: Tensor) -> Tensor:
        """Extract short-, mid-, and long-range local features."""

        ag_channel_first = ag.transpose(1, 2)
        local_features = [
            self._run_causal_branch(ag_channel_first, self.short_branch, self.short_pads),
            self._run_causal_branch(ag_channel_first, self.mid_branch, self.mid_pads),
            self._run_causal_branch(ag_channel_first, self.long_branch, self.long_pads),
        ]
        fused = torch.cat(local_features, dim=1).transpose(1, 2)
        return self.local_proj(fused)

    def _encode_global(self, ag: Tensor) -> Tensor:
        """Encode overlapping patches with a causal Transformer and restore sequence length."""

        tokens = self.global_in_proj(ag)
        padded_tokens, original_len = _pad_for_patch(tokens, self.patch_len, self.stride)
        patches = create_patches(padded_tokens, self.patch_len, self.stride)
        batch_size, num_patches, _, channels = patches.shape
        flat_patches = patches.reshape(batch_size, num_patches, self.patch_len * channels)
        encoded = self.patch_transformer(self.patch_embed(flat_patches))
        decoded = self.patch_out_proj(encoded).reshape(
            batch_size,
            num_patches,
            self.patch_len,
            self.global_dim,
        )
        restored = inverse_patches(decoded, padded_tokens.shape[1], self.stride)
        return restored[:, :original_len, :]

    def forward(self, ag: Tensor) -> Tensor:
        """Return normalized event features with shape [B, T, C]."""

        if ag.dim() == 2:
            ag = ag.unsqueeze(-1)

        local_feature = self._encode_local(ag)
        global_feature = self._encode_global(ag)
        raw_feature = self.raw_proj(ag)
        return self.output_norm(torch.cat([local_feature, global_feature, raw_feature], dim=-1))


class SlowStateBranch(nn.Module):
    """Infer a bounded slow structural state from fast response and physics features."""

    def __init__(
        self,
        *,
        input_dim: int,
        slow_state_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=int(input_dim),
            hidden_size=int(slow_state_dim),
            num_layers=1,
            batch_first=True,
        )
        self.out = nn.Sequential(
            nn.LayerNorm(int(slow_state_dim)),
            nn.Dropout(dropout),
            nn.Linear(int(slow_state_dim), int(slow_state_dim)),
            nn.Tanh(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return a bounded slow state with shape [B, T, slow_state_dim]."""

        h, _ = self.gru(x)
        return self.out(h)


class MSPhyLSTM(nn.Module):
    """Event/physics-state encoder, two-layer LSTM, and displacement head."""

    def __init__(
        self,
        *,
        n_floors: int,
        event_local_dim: int,
        event_global_dim: int,
        event_raw_dim: int,
        event_patch_len: int,
        event_stride: int,
        event_transformer_model_dim: int,
        event_transformer_heads: int,
        event_transformer_layers: int,
        event_transformer_ff_dim: int,
        event_conv_hidden_dim: int,
        physics_state_dim: int,
        physics_state_proj_dim: int,
        lstm_hidden_size: int,
        lstm_num_layers: int,
        response_ffn_hidden_dim: int,
        use_slow_state_branch: bool = False,
        slow_state_dim: int = 16,
        use_physics_state_in_fast: bool = False,
        use_residual_head: bool = False,
        residual_head_hidden: int = 64,
        residual_energy_index: int = 6,
        residual_gate_threshold: float = 0.85,
        dropout: float = 0.1,
        activation: str = 'gelu',
    ) -> None:
        super().__init__()
        self.n_floors = int(n_floors)
        self.event_dim = int(event_local_dim + event_global_dim + event_raw_dim)
        self.physics_state_dim = int(physics_state_dim)
        self.physics_state_proj_dim = int(physics_state_proj_dim)
        self.use_physics_state = self.physics_state_dim > 0 and self.physics_state_proj_dim > 0
        self.use_physics_state_in_fast = bool(use_physics_state_in_fast) and self.use_physics_state
        self.use_slow_state_branch = bool(use_slow_state_branch)
        self.needs_phys_feature = self.use_physics_state and (
            self.use_physics_state_in_fast or self.use_slow_state_branch
        )
        self.slow_state_dim = int(slow_state_dim)

        self.event_encoder = EventEncoder(
            local_dim=event_local_dim,
            global_dim=event_global_dim,
            raw_dim=event_raw_dim,
            conv_hidden=event_conv_hidden_dim,
            patch_len=event_patch_len,
            stride=event_stride,
            transformer_model_dim=event_transformer_model_dim,
            transformer_heads=event_transformer_heads,
            transformer_layers=event_transformer_layers,
            transformer_ff_dim=event_transformer_ff_dim,
            dropout=dropout,
            activation=activation,
        )

        if self.use_physics_state:
            self.physics_state_norm = nn.LayerNorm(self.physics_state_dim)
            self.physics_state_proj = nn.Sequential(
                nn.Linear(self.physics_state_dim, self.physics_state_proj_dim),
                get_activation_fn(activation),
                nn.Dropout(dropout),
            )
        else:
            self.physics_state_norm = None
            self.physics_state_proj = None

        self.lstm_input_dim = self.event_dim + (
            self.physics_state_proj_dim if self.use_physics_state_in_fast else 0
        )
        self.lstm_input_norm = nn.LayerNorm(self.lstm_input_dim)
        self.response_lstm = nn.LSTM(
            input_size=self.lstm_input_dim,
            hidden_size=int(lstm_hidden_size),
            num_layers=int(lstm_num_layers),
            batch_first=True,
            dropout=dropout if int(lstm_num_layers) > 1 else 0.0,
        )

        if self.use_slow_state_branch:
            slow_input_dim = int(lstm_hidden_size) + (
                self.physics_state_proj_dim if self.use_physics_state else 0
            )
            self.slow_state_branch = SlowStateBranch(
                input_dim=slow_input_dim,
                slow_state_dim=self.slow_state_dim,
                dropout=dropout,
            )
            response_input_dim = int(lstm_hidden_size) + self.slow_state_dim
        else:
            self.slow_state_branch = None
            response_input_dim = int(lstm_hidden_size)

        self.response_input_dim = int(response_input_dim)
        self.response_head = _build_ffn(
            input_dim=response_input_dim,
            hidden_dim=int(response_ffn_hidden_dim),
            output_dim=self.n_floors,
            dropout=dropout,
            activation=activation,
        )

        # Gated residual-offset head: predicts one signed constant per floor from
        # a global summary of the record, applied only in the free-vibration tail
        # via an energy-progress gate. This decouples the permanent (DC) offset
        # from the oscillatory waveform so optimizing it cannot distort the main
        # shaking response.
        self.use_residual_head = bool(use_residual_head)
        self.residual_energy_index = int(residual_energy_index)
        self.residual_gate_threshold = float(residual_gate_threshold)
        if self.use_residual_head:
            summary_dim = int(lstm_hidden_size) + 2 * self.response_input_dim
            self.residual_head = nn.Sequential(
                nn.LayerNorm(summary_dim),
                nn.Linear(summary_dim, int(residual_head_hidden)),
                get_activation_fn(activation),
                nn.Dropout(dropout),
                nn.Linear(int(residual_head_hidden), self.n_floors),
            )
            # Start near zero so the head does not perturb a good baseline early.
            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.zeros_(self.residual_head[-1].bias)
        else:
            self.residual_head = None

    def _build_phys_feature(self, event_feature: Tensor, physics_state: Tensor | None) -> Tensor | None:
        """Project physics-state features for the slow branch and optional old fast input."""

        if not self.needs_phys_feature:
            return None
        if physics_state is None:
            raise ValueError('physics_state is required when physics-state features are enabled.')
        if physics_state.dim() != 3 or physics_state.shape[:2] != event_feature.shape[:2]:
            raise ValueError(
                f'physics_state shape {tuple(physics_state.shape)} is incompatible with '
                f'event_feature shape {tuple(event_feature.shape)}.'
            )
        if physics_state.shape[-1] != self.physics_state_dim:
            raise ValueError(
                f'physics_state last dim {physics_state.shape[-1]} != {self.physics_state_dim}.'
            )
        return self.physics_state_proj(self.physics_state_norm(physics_state))

    def _build_lstm_input(self, event_feature: Tensor, phys_feature: Tensor | None) -> Tensor:
        """Build the fast-branch input. Default keeps physics_state out of h_fast."""

        if not self.use_physics_state_in_fast:
            return event_feature
        if phys_feature is None:
            raise ValueError('phys_feature is required when use_physics_state_in_fast=True.')
        return torch.cat([event_feature, phys_feature], dim=-1)

    def _build_decoder_input(
        self,
        h_fast: Tensor,
        phys_feature: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        """Add slow_state to the decoder input when the slow branch is enabled."""

        if self.slow_state_branch is None:
            return h_fast, None

        slow_parts = [h_fast]
        if phys_feature is not None:
            slow_parts.append(phys_feature)
        slow_input = torch.cat(slow_parts, dim=-1)
        slow_state = self.slow_state_branch(slow_input)
        return torch.cat([h_fast, slow_state], dim=-1), slow_state

    def _run_response_lstm(self, lstm_input: Tensor) -> tuple[Tensor, Tensor]:
        """Run the full sequence through the response LSTM.

        Returns the per-step output and the last-layer final hidden state, which
        summarizes the whole causal history for the residual-offset head.
        """

        lstm_input = self.lstm_input_norm(lstm_input)
        lstm_output, (h_n, _) = self.response_lstm(lstm_input)
        return lstm_output, h_n[-1]

    def _build_residual_offset(
        self,
        decoder_input: Tensor,
        h_last: Tensor,
        physics_state: Tensor | None,
    ) -> tuple[Tensor, Tensor] | tuple[None, None]:
        """Predict a per-floor permanent offset and its tail gate."""

        if self.residual_head is None:
            return None, None
        if physics_state is None:
            raise ValueError('physics_state is required when use_residual_head=True.')

        summary = torch.cat(
            [h_last, decoder_input.mean(dim=1), decoder_input[:, -1, :]],
            dim=-1,
        )
        offset = self.residual_head(summary)  # [B, n_floors]

        energy = physics_state[..., self.residual_energy_index]  # [B, T]
        thr = self.residual_gate_threshold
        gate = ((energy - thr) / max(1.0 - thr, 1e-6)).clamp(0.0, 1.0)  # [B, T]
        return offset, gate

    def forward(
        self,
        ag: Tensor,
        physics_state: Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> dict[str, Tensor]:
        """Predict inter-story displacement; optionally return diagnostics."""

        if ag.dim() == 2:
            ag = ag.unsqueeze(-1)

        event_feature = self.event_encoder(ag)
        phys_feature = self._build_phys_feature(event_feature, physics_state)
        lstm_input = self._build_lstm_input(event_feature, phys_feature)
        h_fast, h_last = self._run_response_lstm(lstm_input)
        decoder_input, slow_state = self._build_decoder_input(h_fast, phys_feature)
        inter_u = self.response_head(decoder_input)

        offset, gate = self._build_residual_offset(decoder_input, h_last, physics_state)
        if offset is not None:
            inter_u = inter_u + offset.unsqueeze(1) * gate.unsqueeze(-1)

        outputs = {
            'inter_u': inter_u,
        }
        if slow_state is not None:
            outputs['slow_state'] = slow_state
        if return_diagnostics:
            outputs.update({
                'event_feature': event_feature,
                'lstm_input': lstm_input,
                'lstm_output': h_fast,
                'decoder_input': decoder_input,
            })
            if phys_feature is not None:
                outputs['phys_feature'] = phys_feature
            if offset is not None:
                outputs['residual_offset'] = offset
                outputs['residual_gate'] = gate
        return outputs
