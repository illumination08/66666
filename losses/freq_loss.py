from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn as nn

__all__ = ['FrequencyDomainLoss']


class FrequencyDomainLoss(nn.Module):
    """Frequency-domain reconstruction loss based on FFT-domain differences."""

    def __init__(
        self,
        mode: Literal['rfft', 'fft', 'rfft2'] = 'rfft',
        loss_type: Literal['MAE', 'MSE'] = 'MAE',
        spectrum_type: str = 'complex',
        fft_dim: int = 1,
        weight: float = 1.0,
        low_freq_weight: Optional[float] = None,
        high_freq_cutoff: Optional[float] = None,
    ):
        super().__init__()
        self.mode = mode
        self.loss_type = loss_type
        self.spectrum_type = spectrum_type
        self.fft_dim = fft_dim
        self.weight = weight
        self.low_freq_weight = low_freq_weight
        self.high_freq_cutoff = high_freq_cutoff

    def _compute_fft(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the configured FFT transform along the target dimension."""

        if self.mode == 'rfft':
            return torch.fft.rfft(x, dim=self.fft_dim)
        if self.mode == 'fft':
            return torch.fft.fft(x, dim=self.fft_dim)
        if self.mode == 'rfft2':
            return torch.fft.rfft2(x)
        raise ValueError(f'Unsupported mode: {self.mode}')

    def _compute_spectrum_diff(self, pred_fft: torch.Tensor, true_fft: torch.Tensor) -> torch.Tensor:
        """Build the spectrum-domain residual used for loss calculation."""

        if self.spectrum_type == 'complex':
            return pred_fft - true_fft
        raise ValueError(f'Unsupported spectrum_type: {self.spectrum_type}')

    def _apply_frequency_weighting(self, diff: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Optionally upweight low frequencies and suppress tail frequencies."""

        del seq_len
        if self.low_freq_weight is None and self.high_freq_cutoff is None:
            return diff

        freq_len = diff.shape[self.fft_dim]
        weights = torch.ones(freq_len, device=diff.device)
        if self.low_freq_weight is not None:
            low_freq_idx = max(1, int(freq_len * 0.1))
            weights[:low_freq_idx] = self.low_freq_weight
        if self.high_freq_cutoff is not None:
            cutoff_idx = int(freq_len * self.high_freq_cutoff)
            weights[cutoff_idx:] = 0.0

        shape = [1] * diff.dim()
        shape[self.fft_dim] = freq_len
        return diff * weights.view(*shape)

    def _aggregate_loss(self, diff: torch.Tensor) -> torch.Tensor:
        """Reduce the spectrum residual into a scalar loss."""

        if self.loss_type == 'MAE':
            return diff.abs().mean()
        if self.loss_type == 'MSE':
            return (diff.abs() ** 2).mean()
        raise ValueError(f'Unsupported loss_type: {self.loss_type}')

    def forward(
        self,
        pred: torch.Tensor,
        true: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compare prediction and target in the configured frequency domain."""

        del mask
        if pred.dim() == 2:
            pred = pred.unsqueeze(-1)
            true = true.unsqueeze(-1)

        pred_fft = self._compute_fft(pred)
        true_fft = self._compute_fft(true)
        diff = self._compute_spectrum_diff(pred_fft, true_fft)
        diff = self._apply_frequency_weighting(diff, pred.shape[self.fft_dim])
        loss = self._aggregate_loss(diff)
        return self.weight * loss
