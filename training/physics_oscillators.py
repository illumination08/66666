"""Damped SDOF oscillator (modal free-vibration) features.

The existing physics_state channels are all energy/envelope accumulators that
either saturate to a constant or decay to zero once the ground motion stops.
None of them oscillate, so in the free-vibration tail (ag -> 0) the network
receives no signal that keeps ringing and its prediction collapses toward zero.

This module drives a small bank of damped single-degree-of-freedom oscillators
with the (normalized) ground acceleration:

    x'' + 2 * zeta * w * x' + w**2 * x = -ag

After ag returns to zero each oscillator keeps free-vibrating and decaying at
its own physical rate, providing the network with a ready-made basis of
free-vibration waveforms to combine. This is the modal-superposition / Green's
function inductive bias the model was missing in the tail.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def compute_oscillator_bank(
    ag: np.ndarray,
    dt: float,
    freqs_hz: Sequence[float],
    damping: float | Sequence[float],
    *,
    include_velocity: bool = True,
) -> np.ndarray:
    """Return damped-oscillator response features for a batch of records.

    Args:
        ag: Ground acceleration, shape [N, T] (already normalized like the
            signal fed to the model).
        dt: Time step in seconds.
        freqs_hz: Natural frequencies of the oscillator bank, in Hz.
        damping: Damping ratio shared by all oscillators, or one per frequency.
        include_velocity: Append oscillator velocities as extra channels.

    Returns:
        Array of shape [N, T, C] with C = len(freqs_hz) * (2 if velocity else 1).
        Channel ordering is [u_0, ..., u_{K-1}, v_0, ..., v_{K-1}].
    """

    ag = np.asarray(ag, dtype=np.float64)
    if ag.ndim != 2:
        raise ValueError(f'ag must be 2-D [N, T], got shape {ag.shape}.')

    n_samples, n_steps = ag.shape
    freqs = np.asarray(list(freqs_hz), dtype=np.float64)
    n_osc = freqs.shape[0]
    if n_osc == 0:
        raise ValueError('freqs_hz must contain at least one frequency.')

    if np.isscalar(damping):
        zeta = np.full(n_osc, float(damping), dtype=np.float64)
    else:
        zeta = np.asarray(list(damping), dtype=np.float64)
        if zeta.shape[0] != n_osc:
            raise ValueError('damping length must match freqs_hz length.')

    # Average-acceleration Newmark-beta (gamma=0.5, beta=0.25), matching the
    # MATLAB spectral-acceleration integrator used to build the dataset.
    gamma = 0.5
    beta = 0.25
    wn = 2.0 * np.pi * freqs            # [K]
    m = 1.0
    k = wn ** 2 * m                     # [K]
    c = 2.0 * zeta * wn * m             # [K]

    a0 = 1.0 / (beta * dt ** 2)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = dt * (gamma / (2.0 * beta) - 1.0)
    keff = k + a0 * m + a1 * c          # [K]

    u = np.zeros((n_samples, n_osc), dtype=np.float64)
    v = np.zeros((n_samples, n_osc), dtype=np.float64)
    a = np.zeros((n_samples, n_osc), dtype=np.float64)
    a[:] = -ag[:, [0]]                  # relative acceleration at t=0

    u_hist = np.zeros((n_samples, n_steps, n_osc), dtype=np.float64)
    v_hist = np.zeros((n_samples, n_steps, n_osc), dtype=np.float64)
    u_hist[:, 0, :] = u
    v_hist[:, 0, :] = v

    for t in range(1, n_steps):
        ag_t = ag[:, [t]]              # [N, 1] broadcasts over oscillators
        p_eff = -ag_t + m * (a0 * u + a2 * v + a3 * a) + c * (a1 * u + a4 * v + a5 * a)
        u_new = p_eff / keff
        a_new = a0 * (u_new - u) - a2 * v - a3 * a
        v_new = v + dt * ((1.0 - gamma) * a + gamma * a_new)
        u, v, a = u_new, v_new, a_new
        u_hist[:, t, :] = u
        v_hist[:, t, :] = v

    if include_velocity:
        feats = np.concatenate([u_hist, v_hist], axis=-1)
    else:
        feats = u_hist
    return feats.astype(np.float32)


def standardize_per_channel(
    feats: np.ndarray,
    train_idx: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Standardize each channel to unit train-set std (mean already ~0).

    Stats are computed on the train split only to avoid leakage, then applied
    to every sample so the appended channels are O(1) before the model's
    LayerNorm over the physics-state feature dimension.
    """

    train_feats = feats[train_idx]
    std = train_feats.reshape(-1, feats.shape[-1]).std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return (feats / std).astype(np.float32)
