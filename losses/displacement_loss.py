from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.freq_loss import FrequencyDomainLoss

__all__ = ['DisplacementLoss']


class DisplacementLoss(nn.Module):
    """Displacement reconstruction loss with optional frequency-domain matching."""

    def __init__(
        self,
        lambda_inter_u: float = 1.0,
        use_freq_loss: bool = True,
        lambda_freq_inter_u: float = 4.0,
        freq_loss_type: str = 'MAE',
        freq_spectrum_type: str = 'complex',
        lambda_slow_state_norm: float = 0.0,
        tail_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.lambda_inter_u = float(lambda_inter_u)
        self.use_freq_loss = bool(use_freq_loss)
        self.lambda_freq_inter_u = float(lambda_freq_inter_u)
        self.lambda_slow_state_norm = float(lambda_slow_state_norm)
        self.tail_loss_weight = float(tail_loss_weight)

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

    def _build_time_weight(
        self,
        time_weight: Optional[torch.Tensor],
        reference: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Broadcast optional tail-time weights to one response channel."""

        if time_weight is None or self.tail_loss_weight <= 0.0:
            return None
        weight = time_weight.to(device=reference.device, dtype=reference.dtype)
        if weight.dim() == 2:
            weight = weight.unsqueeze(-1)
        if weight.shape[:2] != reference.shape[:2]:
            raise ValueError(
                f'time_weight shape {tuple(weight.shape)} is incompatible with '
                f'reference shape {tuple(reference.shape)}.'
            )
        return 1.0 + self.tail_loss_weight * weight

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
        time_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute one scalar displacement loss per floor."""

        pred_u = outputs['inter_u']
        true_u = targets['inter_u']
        weights = self._prepare_sample_weight(sample_weight, pred_u)
        response_time_weight = self._build_time_weight(time_weight, pred_u)

        data_u_losses = []
        freq_u_losses = []
        tail_u_losses = []
        for story_idx in range(pred_u.shape[-1]):
            pred_story = pred_u[:, :, story_idx:story_idx + 1]
            true_story = true_u[:, :, story_idx:story_idx + 1]
            squared_error = F.mse_loss(pred_story, true_story, reduction='none')
            if response_time_weight is not None:
                weighted_error = squared_error * response_time_weight
                denom = torch.clamp(response_time_weight.sum(dim=(1, 2)), min=1e-12)
                data_per_sample = weighted_error.sum(dim=(1, 2)) / denom
                tail_mask = (response_time_weight > 1.0).to(dtype=pred_story.dtype)
                tail_denom = torch.clamp(tail_mask.sum(dim=(1, 2)), min=1e-12)
                tail_u_losses.append(self._weighted_mean((squared_error * tail_mask).sum(dim=(1, 2)) / tail_denom, weights))
            else:
                data_per_sample = squared_error.mean(dim=(1, 2))
                tail_u_losses.append(pred_u.new_tensor(0.0))
            data_u_losses.append(self._weighted_mean(data_per_sample, weights))
            freq_u_losses.append(self._weighted_mean(self._freq_loss_per_sample(pred_story, true_story), weights))

        return {
            'data_u': torch.stack(data_u_losses, dim=0),
            'freq_u': torch.stack(freq_u_losses, dim=0),
            'tail_u': torch.stack(tail_u_losses, dim=0),
        }

    def _build_log_dict(
        self,
        floor_losses: torch.Tensor,
        component_losses: Dict[str, torch.Tensor],
        regularization_losses: Dict[str, torch.Tensor],
        total_loss: torch.Tensor,
    ) -> Dict[str, float]:
        """Convert tensor losses into flat scalar logs."""

        log_dict = {
            'loss_inter_u': component_losses['data_u'].mean().item(),
            'loss_freq_inter_u': component_losses['freq_u'].mean().item(),
            'loss_tail_inter_u': component_losses['tail_u'].mean().item(),
            'loss_slow_state_norm': regularization_losses['slow_state_norm'].item(),
            'floor_loss_mean': floor_losses.mean().item(),
            'total_loss': total_loss.item(),
        }
        for floor_idx in range(floor_losses.shape[0]):
            log_dict[f'floor{floor_idx + 1}_loss'] = floor_losses[floor_idx].item()
        return log_dict

    def _compute_regularization_losses(
        self,
        outputs: Dict[str, torch.Tensor],
        sample_weight: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute optional regularization terms for model-internal states."""

        pred_u = outputs['inter_u']
        zero = pred_u.new_tensor(0.0)
        slow_state = outputs.get('slow_state')
        if slow_state is None or self.lambda_slow_state_norm <= 0.0:
            return {'slow_state_norm': zero}

        weights = self._prepare_sample_weight(sample_weight, slow_state)
        per_sample_norm = torch.mean(slow_state ** 2, dim=(1, 2))
        return {
            'slow_state_norm': self._weighted_mean(per_sample_norm, weights),
        }

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        sample_weight: Optional[torch.Tensor] = None,
        time_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the weighted displacement-only total loss."""

        component_losses = self._compute_floorwise_losses(
            outputs,
            targets,
            sample_weight=sample_weight,
            time_weight=time_weight,
        )
        floor_losses = (
            self.lambda_inter_u * component_losses['data_u'] +
            self.lambda_freq_inter_u * component_losses['freq_u']
        )
        regularization_losses = self._compute_regularization_losses(outputs, sample_weight=sample_weight)
        total_loss = (
            floor_losses.mean() +
            self.lambda_slow_state_norm * regularization_losses['slow_state_norm']
        )
        return total_loss, self._build_log_dict(
            floor_losses=floor_losses,
            component_losses=component_losses,
            regularization_losses=regularization_losses,
            total_loss=total_loss,
        )
