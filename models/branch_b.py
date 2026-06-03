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


def _build_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    dropout: float,
    activation: str,
) -> nn.Sequential:
    """Build a normalized two-layer MLP head."""

    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, hidden_dim),
        get_activation_fn(activation),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


def _build_projector(
    input_dim: int,
    output_dim: int,
    *,
    dropout: float,
    activation: str,
) -> nn.Sequential:
    """Project time-step features into a branch-specific hidden space."""

    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, output_dim),
        get_activation_fn(activation),
        nn.Dropout(dropout),
    )


class BranchContextFusion(nn.Module):
    """Inject trunk context into the displacement branch through a learned scale."""

    def __init__(
        self,
        *,
        input_dim: int,
        displacement_dim: int,
        init_scale: float,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        self.displacement_value = _build_projector(
            input_dim=input_dim,
            output_dim=displacement_dim,
            dropout=dropout,
            activation=activation,
        )
        self.alpha_u = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, context: Tensor) -> Tensor:
        return self.alpha_u * self.displacement_value(context)

    def get_alphas(self) -> dict[str, float]:
        return {
            'alpha_v': 0.0,
            'alpha_u': float(self.alpha_u.detach().item()),
        }


class CausalConvBlock(nn.Module):
    """Single-kernel causal Conv1d block for per-step branch features."""

    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.norm = nn.LayerNorm(int(input_dim))
        self.conv = nn.Conv1d(int(input_dim), int(output_dim), kernel_size=self.kernel_size)
        self.act = get_activation_fn(activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x).transpose(1, 2)
        x = F.pad(x, (self.kernel_size - 1, 0))
        x = self.conv(x).transpose(1, 2)
        return self.dropout(self.act(x))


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


class DualResponseBranch(nn.Module):
    """Predict inter-story displacement and velocity from shared trunk states."""

    def __init__(
        self,
        *,
        n_dof: int,
        dt: float,
        input_dim: int,
        velocity_project_dim: int,
        displacement_project_dim: int,
        branch_context_dim: int,
        context_residual_init_scale: float,
        velocity_conv_kernel_size: int,
        velocity_hidden_dim: int,
        velocity_num_layers: int,
        velocity_decoder_hidden_dim: int,
        displacement_conv_kernel_size: int,
        displacement_hidden_dim: int,
        displacement_num_layers: int,
        displacement_decoder_hidden_dim: int,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        self.n_dof = int(n_dof)
        self.dt = float(dt)
        self.velocity_projector = _build_projector(
            input_dim=input_dim,
            output_dim=velocity_project_dim,
            dropout=dropout,
            activation=activation,
        )
        self.vel_conv = CausalConvBlock(
            input_dim=int(velocity_project_dim),
            output_dim=int(velocity_project_dim),
            kernel_size=velocity_conv_kernel_size,
            dropout=dropout,
            activation=activation,
        )
        self.displacement_projector = _build_projector(
            input_dim=input_dim,
            output_dim=displacement_project_dim,
            dropout=dropout,
            activation=activation,
        )
        self.context_residual = BranchContextFusion(
            input_dim=branch_context_dim,
            displacement_dim=displacement_project_dim,
            init_scale=context_residual_init_scale,
            dropout=dropout,
            activation=activation,
        )
        self.disp_conv = CausalConvBlock(
            input_dim=int(displacement_project_dim),
            output_dim=int(displacement_project_dim),
            kernel_size=int(displacement_conv_kernel_size),
            dropout=dropout,
            activation=activation,
        )
        self.vel_lstm = nn.LSTM(
            input_size=int(velocity_project_dim),
            hidden_size=velocity_hidden_dim,
            num_layers=velocity_num_layers,
            batch_first=True,
            dropout=dropout if velocity_num_layers > 1 else 0.0,
        )
        self.disp_lstm = nn.LSTM(
            input_size=int(displacement_project_dim),
            hidden_size=displacement_hidden_dim,
            num_layers=displacement_num_layers,
            batch_first=True,
            dropout=dropout if displacement_num_layers > 1 else 0.0,
        )
        self.disp_head = _build_mlp(
            input_dim=displacement_hidden_dim,
            hidden_dim=displacement_decoder_hidden_dim,
            output_dim=self.n_dof,
            dropout=dropout,
            activation=activation,
        )
        self.vel_head = _build_mlp(
            input_dim=velocity_hidden_dim,
            hidden_dim=velocity_decoder_hidden_dim,
            output_dim=self.n_dof,
            dropout=dropout,
            activation=activation,
        )

    def forward(self, shared_h: Tensor, branch_context: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Run the displacement and velocity branches and return diagnostics features."""

        vel_feature = self.velocity_projector(shared_h)
        disp_input = self.displacement_projector(shared_h)
        if branch_context is None:
            raise ValueError('branch_context is required for displacement context residual.')
        disp_input = disp_input + self.context_residual(branch_context)
        vel_feature = self.vel_conv(vel_feature)
        disp_feature = self.disp_conv(disp_input)
        vel_h, _ = self.vel_lstm(vel_feature)
        inter_v = self.vel_head(vel_h)
        disp_h, _ = self.disp_lstm(disp_feature)
        inter_u_base = self.disp_head(disp_h)
        branch_feature = torch.cat([disp_feature, vel_feature], dim=-1)
        return inter_u_base, inter_v, branch_feature

    def get_context_residual_alphas(self) -> dict[str, float]:
        if self.context_residual is None:
            return {'alpha_v': 0.0, 'alpha_u': 0.0}
        return self.context_residual.get_alphas()


class VectorIntegrationPathway(nn.Module):
    """Fuse velocity integration with direct displacement prediction."""

    def __init__(
        self,
        *,
        dt: float,
        n_dof: int,
        hidden_dim: int,
        n_layers: int,
        dropout: float,
        init_alpha: float,
        integration_method: str,
    ) -> None:
        super().__init__()
        self.dt = float(dt)
        self.n_dof = int(n_dof)
        self.integration_method = str(integration_method)
        if self.integration_method not in {'trapezoidal', 'demean_simpson'}:
            raise ValueError(f'Unsupported integration_method: {self.integration_method}')
        self.drift_lstm = nn.LSTM(
            input_size=self.n_dof * 2,
            hidden_size=int(hidden_dim),
            num_layers=int(n_layers),
            batch_first=True,
            dropout=dropout if int(n_layers) > 1 else 0.0,
        )
        self.correction_fc = nn.Sequential(
            nn.Linear(int(hidden_dim), max(1, int(hidden_dim) // 2)),
            nn.SiLU(),
            nn.Linear(max(1, int(hidden_dim) // 2), self.n_dof),
        )
        self.raw_alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        nn.init.zeros_(self.correction_fc[-1].weight)
        nn.init.zeros_(self.correction_fc[-1].bias)

    def _trapezoidal_integrate(self, v: Tensor) -> Tensor:
        """Integrate velocity with the trapezoidal rule."""

        integrated = torch.zeros_like(v)
        if v.shape[1] < 2:
            return integrated
        increments = (v[:, :-1, :] + v[:, 1:, :]) * (0.5 * self.dt)
        integrated[:, 1:, :] = torch.cumsum(increments, dim=1)
        return integrated

    def _demean_simpson_integrate(self, v: Tensor) -> Tensor:
        """Remove mean velocity drift, then integrate with Simpson increments."""

        v = v - torch.mean(v, dim=1, keepdim=True)
        integrated = torch.zeros_like(v)
        if v.shape[1] < 2:
            return integrated

        integrated[:, 1, :] = 0.5 * (v[:, 0, :] + v[:, 1, :]) * self.dt
        if v.shape[1] < 3:
            return integrated

        even_increments = (
            v[:, 0:-2:2, :] + 4.0 * v[:, 1:-1:2, :] + v[:, 2::2, :]
        ) * (self.dt / 3.0)
        integrated[:, 2::2, :] = torch.cumsum(even_increments, dim=1)

        if v.shape[1] > 3:
            odd_increments = (
                v[:, 1:-2:2, :] + 4.0 * v[:, 2:-1:2, :] + v[:, 3::2, :]
            ) * (self.dt / 3.0)
            integrated[:, 3::2, :] = integrated[:, 1:2, :] + torch.cumsum(odd_increments, dim=1)

        return integrated

    def _integrate_velocity(self, v: Tensor) -> Tensor:
        """Dispatch to the configured numerical integration method."""

        if self.integration_method == 'trapezoidal':
            return self._trapezoidal_integrate(v)
        return self._demean_simpson_integrate(v)

    def forward(self, v_pred: Tensor, u_branch: Tensor) -> Tensor:
        """Blend integrated velocity, direct displacement, and learned correction."""

        u_integrated = self._integrate_velocity(v_pred)
        combined = torch.cat([u_integrated, u_branch], dim=-1)
        lstm_out, _ = self.drift_lstm(combined)
        correction = self.correction_fc(lstm_out)
        alpha = torch.sigmoid(self.raw_alpha)
        return alpha * u_integrated + (1.0 - alpha) * u_branch + correction

    def get_alpha(self) -> float:
        with torch.no_grad():
            return torch.sigmoid(self.raw_alpha).item()


class StructuredCorrectionBranch(nn.Module):
    """Main Branch-B model: event encoder, shared trunk, dual response heads, integration."""

    def __init__(
        self,
        *,
        n_floors: int,
        dt: float,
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
        velocity_project_dim: int,
        displacement_project_dim: int,
        context_residual_init_scale: float,
        velocity_conv_kernel_size: int,
        velocity_hidden_dim: int,
        velocity_num_layers: int,
        velocity_decoder_hidden_dim: int,
        displacement_conv_kernel_size: int,
        displacement_hidden_dim: int,
        displacement_num_layers: int,
        displacement_decoder_hidden_dim: int,
        use_integration_pathway: bool,
        integration_hidden_dim: int,
        integration_num_layers: int,
        integration_init_alpha: float,
        integration_method: str,
        dropout: float = 0.1,
        activation: str = 'gelu',
    ) -> None:
        super().__init__()
        self.n_floors = int(n_floors)
        self.event_dim = int(event_local_dim + event_global_dim + event_raw_dim)
        self.physics_state_dim = int(physics_state_dim)
        self.physics_state_proj_dim = int(physics_state_proj_dim)
        self.shared_h_dim = int(lstm_hidden_size)
        self.use_integration_pathway = bool(use_integration_pathway)
        self.use_physics_state = self.physics_state_dim > 0 and self.physics_state_proj_dim > 0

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

        self.trunk_input_dim = self.event_dim + (self.physics_state_proj_dim if self.use_physics_state else 0)
        self.trunk_input_norm = nn.LayerNorm(self.trunk_input_dim)
        self.trunk_lstm = nn.LSTM(
            input_size=self.trunk_input_dim,
            hidden_size=int(lstm_hidden_size),
            num_layers=int(lstm_num_layers),
            batch_first=True,
            dropout=dropout if int(lstm_num_layers) > 1 else 0.0,
        )

        self.response_branch = DualResponseBranch(
            n_dof=self.n_floors,
            dt=dt,
            input_dim=self.shared_h_dim,
            velocity_project_dim=int(velocity_project_dim),
            displacement_project_dim=int(displacement_project_dim),
            branch_context_dim=self.trunk_input_dim,
            context_residual_init_scale=float(context_residual_init_scale),
            velocity_conv_kernel_size=int(velocity_conv_kernel_size),
            velocity_hidden_dim=int(velocity_hidden_dim),
            velocity_num_layers=int(velocity_num_layers),
            velocity_decoder_hidden_dim=int(velocity_decoder_hidden_dim),
            displacement_conv_kernel_size=int(displacement_conv_kernel_size),
            displacement_hidden_dim=int(displacement_hidden_dim),
            displacement_num_layers=int(displacement_num_layers),
            displacement_decoder_hidden_dim=int(displacement_decoder_hidden_dim),
            dropout=dropout,
            activation=activation,
        )

        self.integration_pathway = VectorIntegrationPathway(
            dt=dt,
            n_dof=self.n_floors,
            hidden_dim=int(integration_hidden_dim),
            n_layers=int(integration_num_layers),
            dropout=dropout,
            init_alpha=float(integration_init_alpha),
            integration_method=integration_method,
        ) if self.use_integration_pathway else None

    def _build_trunk_input(self, event_feature: Tensor, physics_state: Tensor | None) -> Tensor:
        """Join event features with optional physics-state features."""

        if not self.use_physics_state:
            return event_feature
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
        phys_feature = self.physics_state_proj(self.physics_state_norm(physics_state))
        return torch.cat([event_feature, phys_feature], dim=-1)

    def _encode_shared_context(self, trunk_input: Tensor) -> Tensor:
        """Encode shared temporal context for both response branches."""

        trunk_input = self.trunk_input_norm(trunk_input)
        trunk_output, _ = self.trunk_lstm(trunk_input)
        return trunk_output

    def forward(
        self,
        ag: Tensor,
        physics_state: Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> dict[str, Tensor]:
        """Predict displacement and velocity; optionally return intermediate diagnostics."""

        if ag.dim() == 2:
            ag = ag.unsqueeze(-1)

        event_feature = self.event_encoder(ag)
        branch_context = self._build_trunk_input(event_feature, physics_state)
        shared_h = self._encode_shared_context(branch_context)

        inter_u_base, inter_v, branch_feature = self.response_branch(
            shared_h,
            branch_context=branch_context,
        )
        inter_u = inter_u_base

        if self.integration_pathway is not None:
            inter_u = self.integration_pathway(inter_v.detach(), inter_u)

        outputs = {
            'inter_u': inter_u,
            'inter_v': inter_v,
            'inter_u_base': inter_u_base,
        }
        if return_diagnostics:
            outputs.update({
                'event_feature': event_feature,
                'shared_h': shared_h,
                'floor_feature': branch_feature,
            })
        return outputs
