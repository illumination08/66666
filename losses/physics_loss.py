from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.differentiator import LearnableDifferentiator
from losses.freq_loss import FrequencyDomainLoss


def _zero_like_scalar(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), device=x.device, dtype=x.dtype)


class EnhancedPhysicsLoss(nn.Module):
    """Combined displacement, velocity, consistency, and frequency-domain loss."""

    def __init__(
        self,
        lambda_inter_u: float = 1.0,
        lambda_inter_v: float = 1.0,
        lambda_inter_u_base: float = 0.0,
        lambda_u_to_v_consistency: float = 1.0,
        use_freq_loss: bool = True,
        lambda_freq_inter_u: float = 7.291771,
        lambda_freq_inter_v: float = 4.149297,
        freq_loss_type: str = 'MAE',
        freq_spectrum_type: str = 'complex',
        dt: float = 0.02,
        diff_kernel_size: int = 5,
        diff_learnable: bool = False,
    ) -> None:
        super().__init__()
        self.lambda_inter_u = float(lambda_inter_u)
        self.lambda_inter_v = float(lambda_inter_v)
        self.lambda_inter_u_base = float(lambda_inter_u_base)
        self.lambda_u_to_v_consistency = float(lambda_u_to_v_consistency)
        self.use_freq_loss = bool(use_freq_loss)
        self.lambda_freq_inter_u = float(lambda_freq_inter_u)
        self.lambda_freq_inter_v = float(lambda_freq_inter_v)

        if self.use_freq_loss:
            self.freq_loss_fn = FrequencyDomainLoss(
                mode='rfft',
                loss_type=freq_loss_type,
                spectrum_type=freq_spectrum_type,
                fft_dim=1,
                weight=1.0,
            )
        else:
            self.freq_loss_fn = None

        self.diff_operator = LearnableDifferentiator(
            kernel_size=diff_kernel_size,
            dt=dt,
            learnable=diff_learnable,
        )

    def _prepare_sample_weight(
        self,
        sample_weight: Optional[torch.Tensor],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast optional per-sample weights to the active batch device."""

        if sample_weight is None:
            return torch.ones(reference.shape[0], device=reference.device, dtype=reference.dtype)
        return sample_weight.to(device=reference.device, dtype=reference.dtype).reshape(-1)

    def _weighted_mean(self, per_sample_loss: torch.Tensor, sample_weight: torch.Tensor) -> torch.Tensor:
        """Compute a stable weighted batch mean."""

        weight_sum = torch.clamp(sample_weight.sum(), min=1e-12)
        return torch.sum(per_sample_loss * sample_weight) / weight_sum

    def _freq_loss_per_sample(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        """Compute per-sample spectrum loss without reducing across the batch."""

        if self.freq_loss_fn is None:
            return torch.zeros(pred.shape[0], device=pred.device, dtype=pred.dtype)
        pred_fft = self.freq_loss_fn._compute_fft(pred)
        true_fft = self.freq_loss_fn._compute_fft(true)
        diff = self.freq_loss_fn._compute_spectrum_diff(pred_fft, true_fft)
        diff = self.freq_loss_fn._apply_frequency_weighting(diff, pred.shape[self.freq_loss_fn.fft_dim])
        diff = diff.abs()
        if self.freq_loss_fn.loss_type == 'MSE':
            diff = diff ** 2
        return self.freq_loss_fn.weight * diff.reshape(diff.shape[0], -1).mean(dim=1)

    def _compute_floorwise_losses(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        sample_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute one scalar loss per floor for every loss component."""

        pred_u = outputs['inter_u']
        pred_u_base = outputs.get('inter_u_base', pred_u)
        pred_v = outputs['inter_v']
        true_u = targets['inter_u']
        true_v = targets['inter_v']
        pred_du = self.diff_operator(pred_u)
        weights = self._prepare_sample_weight(sample_weight, pred_u)

        n_story = pred_u.shape[-1]
        data_u_losses = []
        data_u_base_losses = []
        data_v_losses = []
        consistency_losses = []
        freq_u_losses = []
        freq_v_losses = []

        for story_idx in range(n_story):
            pred_u_story = pred_u[:, :, story_idx:story_idx + 1]
            pred_u_base_story = pred_u_base[:, :, story_idx:story_idx + 1]
            pred_v_story = pred_v[:, :, story_idx:story_idx + 1]
            true_u_story = true_u[:, :, story_idx:story_idx + 1]
            true_v_story = true_v[:, :, story_idx:story_idx + 1]
            pred_du_story = pred_du[:, :, story_idx:story_idx + 1]

            data_u_per_sample = F.mse_loss(pred_u_story, true_u_story, reduction='none').mean(dim=(1, 2))
            data_u_base_per_sample = F.mse_loss(pred_u_base_story, true_u_story, reduction='none').mean(dim=(1, 2))
            data_v_per_sample = F.mse_loss(pred_v_story, true_v_story, reduction='none').mean(dim=(1, 2))
            consistency_per_sample = F.mse_loss(pred_du_story, pred_v_story, reduction='none').mean(dim=(1, 2))

            data_u_losses.append(self._weighted_mean(data_u_per_sample, weights))
            data_u_base_losses.append(self._weighted_mean(data_u_base_per_sample, weights))
            data_v_losses.append(self._weighted_mean(data_v_per_sample, weights))
            consistency_losses.append(self._weighted_mean(consistency_per_sample, weights))
            freq_u_losses.append(self._weighted_mean(self._freq_loss_per_sample(pred_u_story, true_u_story), weights))
            freq_v_losses.append(self._weighted_mean(self._freq_loss_per_sample(pred_v_story, true_v_story), weights))

        return {
            'data_u': torch.stack(data_u_losses, dim=0),
            'data_u_base': torch.stack(data_u_base_losses, dim=0),
            'data_v': torch.stack(data_v_losses, dim=0),
            'consistency': torch.stack(consistency_losses, dim=0),
            'freq_u': torch.stack(freq_u_losses, dim=0),
            'freq_v': torch.stack(freq_v_losses, dim=0),
        }

    def _build_log_dict(
        self,
        floor_losses: torch.Tensor,
        component_losses: Dict[str, torch.Tensor],
        total_loss: torch.Tensor,
    ) -> Dict[str, float]:
        """Convert tensor losses into flat scalar logs."""

        log_dict = {
            'loss_inter_u': component_losses['data_u'].mean().item(),
            'loss_inter_u_base': component_losses['data_u_base'].mean().item(),
            'loss_inter_v': component_losses['data_v'].mean().item(),
            'loss_u_to_v_consistency': component_losses['consistency'].mean().item(),
            'loss_freq_inter_u': component_losses['freq_u'].mean().item(),
            'loss_freq_inter_v': component_losses['freq_v'].mean().item(),
            'floor_loss_mean': floor_losses.mean().item(),
            'total_loss': total_loss.item(),
        }
        for floor_idx in range(floor_losses.shape[0]):
            log_dict[f'floor{floor_idx + 1}_loss'] = floor_losses[floor_idx].item()
        return log_dict

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        ag: torch.Tensor,
        epoch: int = 0,
        is_collocation: bool = False,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the standard weighted total loss."""

        del ag, epoch, is_collocation

        component_losses = self._compute_floorwise_losses(outputs, targets, sample_weight=sample_weight)
        floor_losses = (
            self.lambda_inter_u * component_losses['data_u'] +
            self.lambda_inter_u_base * component_losses['data_u_base'] +
            self.lambda_inter_v * component_losses['data_v'] +
            self.lambda_u_to_v_consistency * component_losses['consistency'] +
            self.lambda_freq_inter_u * component_losses['freq_u'] +
            self.lambda_freq_inter_v * component_losses['freq_v']
        )
        total_loss = floor_losses.mean()
        loss_dict = self._build_log_dict(
            floor_losses=floor_losses,
            component_losses=component_losses,
            total_loss=total_loss,
        )
        return total_loss, loss_dict

    def forward_with_famo(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        ag: torch.Tensor,
        famo_weights: List[float],
        epoch: int = 0,
        is_collocation: bool = False,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float], List[float]]:
        """Compute grouped losses for FAMO-based task reweighting."""

        del ag, epoch, is_collocation

        component_losses = self._compute_floorwise_losses(outputs, targets, sample_weight=sample_weight)
        group_u = (
            self.lambda_inter_u * component_losses['data_u'].mean() +
            self.lambda_inter_u_base * component_losses['data_u_base'].mean() +
            self.lambda_freq_inter_u * component_losses['freq_u'].mean()
        )
        group_v = (
            self.lambda_inter_v * component_losses['data_v'].mean() +
            self.lambda_freq_inter_v * component_losses['freq_v'].mean()
        )
        group_consistency = self.lambda_u_to_v_consistency * component_losses['consistency'].mean()

        w = list(famo_weights)
        famo_scale = float(len(w))
        total_loss = famo_scale * (w[0] * group_u + w[1] * group_v + w[2] * group_consistency)
        floor_losses = (
            self.lambda_inter_u * component_losses['data_u'] +
            self.lambda_inter_u_base * component_losses['data_u_base'] +
            self.lambda_inter_v * component_losses['data_v'] +
            self.lambda_u_to_v_consistency * component_losses['consistency'] +
            self.lambda_freq_inter_u * component_losses['freq_u'] +
            self.lambda_freq_inter_v * component_losses['freq_v']
        )
        loss_dict = self._build_log_dict(
            floor_losses=floor_losses,
            component_losses=component_losses,
            total_loss=total_loss,
        )
        loss_dict.update({
            'loss_group_u': group_u.item(),
            'loss_group_v': group_v.item(),
            'loss_group_consistency': group_consistency.item(),
            'famo_w_u': float(w[0]),
            'famo_w_v': float(w[1]),
            'famo_w_consistency': float(w[2]),
        })
        group_loss_values = [
            group_u.item(),
            group_v.item(),
            group_consistency.item(),
        ]
        return total_loss, loss_dict, group_loss_values
