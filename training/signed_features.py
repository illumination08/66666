"""Direction-aware (signed) cumulative features of the ground motion.

Every existing physics_state channel is built from |ag| or ag**2, so it is
sign-blind: it cannot tell the network which direction the structure drifted.
But the residual / permanent displacement seen in the free-vibration tail is
exactly a *signed* quantity that depends on the asymmetric loading history.

This module adds a few signed running integrals of the (normalized) ground
acceleration so the network has at least some directional history to map onto a
permanent offset:

    vel  = cumsum(ag) * dt              # ground-velocity proxy (signed)
    disp = cumsum(vel) * dt             # ground-displacement proxy (signed)

In the tail (ag -> 0) the velocity proxy settles to a *constant signed value*
(the net integral of ag), which the slow branch / decoder can read out as a
persistent bias - precisely the kind of input the model was missing.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

SIGNED_FEATURE_TYPES = ('vel', 'disp')


def compute_signed_cumulative_features(
    ag: np.ndarray,
    dt: float,
    feature_types: Sequence[str] = SIGNED_FEATURE_TYPES,
) -> np.ndarray:
    """Return signed cumulative features for a batch of records.

    Args:
        ag: Ground acceleration, shape [N, T] (already normalized like the
            signal fed to the model).
        dt: Time step in seconds.
        feature_types: Subset of {'vel', 'disp'} controlling which channels to
            emit, in the given order.

    Returns:
        Array of shape [N, T, C] with C = len(feature_types).
    """

    ag = np.asarray(ag, dtype=np.float64)
    if ag.ndim != 2:
        raise ValueError(f'ag must be 2-D [N, T], got shape {ag.shape}.')

    vel = np.cumsum(ag, axis=1) * dt
    disp = np.cumsum(vel, axis=1) * dt

    available = {'vel': vel, 'disp': disp}
    channels = []
    for name in feature_types:
        if name not in available:
            raise ValueError(f'Unknown signed feature type: {name!r}.')
        channels.append(available[name])

    feats = np.stack(channels, axis=-1)
    return feats.astype(np.float32)


def standardize_per_channel(
    feats: np.ndarray,
    train_idx: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Standardize each channel to zero train-mean / unit train-std.

    Stats are computed on the train split only to avoid leakage. Unlike the
    oscillator features, signed integrals can carry a non-zero mean, so we
    subtract it as well to keep the channels well-conditioned for the model's
    LayerNorm over the physics-state feature dimension.
    """

    train_feats = feats[train_idx].reshape(-1, feats.shape[-1])
    mean = train_feats.mean(axis=0)
    std = train_feats.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return ((feats - mean) / std).astype(np.float32)
