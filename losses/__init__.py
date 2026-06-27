"""Loss functions for displacement and frequency-domain objectives."""

from losses.displacement_loss import DisplacementLoss
from losses.freq_loss import FrequencyDomainLoss

__all__ = [
    'DisplacementLoss',
    'FrequencyDomainLoss',
]
