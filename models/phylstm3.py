from __future__ import annotations

import torch
import torch.nn as nn

from models.branch_b import StructuredCorrectionBranch


class PhyLSTM3(nn.Module):

    def __init__(
        self,
        *,
        dt: float = 0.02,
        n_dof: int = 3,
        event_local_dim: int = 8,
        event_global_dim: int = 8,
        event_raw_dim: int = 4,
        event_patch_len: int = 16,
        event_stride: int = 12,
        event_transformer_model_dim: int = 64,
        event_transformer_heads: int = 4,
        event_transformer_layers: int = 1,
        event_transformer_ff_dim: int = 128,
        event_conv_hidden_dim: int = 32,
        physics_state_dim: int = 0,
        physics_state_proj_dim: int = 0,
        lstm_hidden_size: int = 128,
        lstm_num_layers: int = 1,
        velocity_project_dim: int = 96,
        displacement_project_dim: int = 128,
        context_residual_init_scale: float = 0.0,
        velocity_conv_kernel_size: int = 3,
        velocity_hidden_dim: int = 96,
        velocity_num_layers: int = 1,
        velocity_decoder_hidden_dim: int = 32,
        displacement_conv_kernel_size: int = 7,
        displacement_hidden_dim: int = 96,
        displacement_num_layers: int = 1,
        displacement_decoder_hidden_dim: int = 32,
        use_integration_pathway: bool = True,
        integration_method: str = 'demean_simpson',
        integration_hidden_dim: int = 64,
        integration_num_layers: int = 1,
        integration_init_alpha: float = -0.986950,
        model_dropout: float = 0.1,
        model_activation: str = 'gelu',
    ) -> None:
        super().__init__()
        self.dt = dt
        self.n_dof = n_dof
        self.branch_b = StructuredCorrectionBranch(
            n_floors=n_dof,
            dt=dt,
            event_local_dim=event_local_dim,
            event_global_dim=event_global_dim,
            event_raw_dim=event_raw_dim,
            event_patch_len=event_patch_len,
            event_stride=event_stride,
            event_transformer_model_dim=event_transformer_model_dim,
            event_transformer_heads=event_transformer_heads,
            event_transformer_layers=event_transformer_layers,
            event_transformer_ff_dim=event_transformer_ff_dim,
            event_conv_hidden_dim=event_conv_hidden_dim,
            physics_state_dim=physics_state_dim,
            physics_state_proj_dim=physics_state_proj_dim,
            lstm_hidden_size=lstm_hidden_size,
            lstm_num_layers=lstm_num_layers,
            velocity_project_dim=velocity_project_dim,
            displacement_project_dim=displacement_project_dim,
            context_residual_init_scale=context_residual_init_scale,
            velocity_conv_kernel_size=velocity_conv_kernel_size,
            velocity_hidden_dim=velocity_hidden_dim,
            velocity_num_layers=velocity_num_layers,
            velocity_decoder_hidden_dim=velocity_decoder_hidden_dim,
            displacement_conv_kernel_size=displacement_conv_kernel_size,
            displacement_hidden_dim=displacement_hidden_dim,
            displacement_num_layers=displacement_num_layers,
            displacement_decoder_hidden_dim=displacement_decoder_hidden_dim,
            use_integration_pathway=use_integration_pathway,
            integration_method=integration_method,
            integration_hidden_dim=integration_hidden_dim,
            integration_num_layers=integration_num_layers,
            integration_init_alpha=integration_init_alpha,
            dropout=model_dropout,
            activation=model_activation,
        )

    def forward(
        self,
        ag: torch.Tensor,
        physics_state: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward inputs to Branch-B and keep the public model API stable."""

        return self.branch_b(
            ag=ag,
            physics_state=physics_state,
            return_diagnostics=return_diagnostics,
        )
