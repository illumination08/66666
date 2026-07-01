"""Build a GROUP-AWARE train/val/test split, stratified by residual magnitude.

Critical dataset fact: the 548 samples come from ~100 base ground motions, each
scaled to several intensity levels (contiguous index blocks; group sizes 1-16).
Splitting at the sample level lets scaled siblings of the same base motion land
in different splits, so the model sees the (shape-identical) waveform in training
and is then tested on a scaled copy -> leakage that inflates test metrics.

Fix: split at the GROUP (base-motion) level so no base motion crosses splits.
Groups are detected as connected components of pairwise ag shape-correlation
(> 0.999 after mean removal and L2 normalization, i.e. identical up to scale).

Groups are stratified by (majority cluster x group |residual| bin, where the
group residual = max |residual| over its scaled siblings), then allocated with a
streaming largest-deficit apportioner so rare high-residual base motions are
spread across all splits. Stratifying on the target for splitting is standard
and not leakage (the model never sees test targets during training).
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import numpy as np

from config import HyperParameters
from training.data import load_mrf_data


def compute_abs_residual(Y: np.ndarray, tail_fraction: float) -> np.ndarray:
    """Per-sample permanent residual = |mean over tail window, averaged over stories|."""

    T = Y.shape[1]
    t0 = int(T * (1.0 - tail_fraction))
    return np.abs(Y[:, t0:, :].mean(axis=1).mean(axis=1))


def build_motion_groups(X: np.ndarray, thr: float = 0.999) -> np.ndarray:
    """Group samples that are the same base motion up to scaling.

    Returns an int array group_id[i] via connected components of the
    shape-correlation graph (mean-removed, L2-normalized dot product > thr).
    """

    Xz = X - X.mean(axis=1, keepdims=True)
    Xn = Xz / np.maximum(np.linalg.norm(Xz, axis=1, keepdims=True), 1e-9)
    adj = (Xn @ Xn.T) > thr
    n = X.shape[0]
    np.fill_diagonal(adj, True)
    group_id = np.full(n, -1, dtype=np.int64)
    cid = 0
    for i in range(n):
        if group_id[i] >= 0:
            continue
        stack = [i]
        group_id[i] = cid
        while stack:
            u = stack.pop()
            for v in np.where(adj[u])[0]:
                if group_id[v] < 0:
                    group_id[v] = cid
                    stack.append(int(v))
        cid += 1
    return group_id


def arias_intensity(X: np.ndarray, dt: float = 0.02) -> np.ndarray:
    """Per-sample Arias-like intensity proxy (proportional to the integral of ag^2)."""

    return (X ** 2).sum(axis=1) * dt


def build_group_strata(
    group_id: np.ndarray,
    absres: np.ndarray,
    arias: np.ndarray,
    resid_bins: Tuple[float, ...],
    intensity_bins: Tuple[float, ...],
):
    """Stratify base-motion groups by (group |residual| bin x group intensity bin).

    Both descriptors use the group max over its scaled siblings, so a base motion
    that can produce a large residual or a very intense shake is stratified by its
    strongest sibling. Controlling both axes keeps the extreme *target* (residual)
    and the extreme *input* (intensity) from piling into one split (which would
    otherwise create an unfair OOD test set). Returns (strata, res_edges).
    """

    n_groups = int(group_id.max()) + 1
    group_res = np.zeros(n_groups)
    group_int = np.zeros(n_groups)
    for g in range(n_groups):
        members = np.where(group_id == g)[0]
        group_res[g] = absres[members].max()
        group_int[g] = arias[members].max()

    res_edges = np.quantile(group_res, list(resid_bins))
    int_edges = np.quantile(group_int, list(intensity_bins))
    res_bin = np.digitize(group_res, res_edges)
    int_bin = np.digitize(group_int, int_edges)
    strata: List[np.ndarray] = []
    for rb in np.unique(res_bin):
        for ib in np.unique(int_bin):
            s = np.where((res_bin == rb) & (int_bin == ib))[0]
            if s.size:
                strata.append(s)
    return strata, res_edges


def streaming_allocate(strata: List[np.ndarray], ratios: np.ndarray, seed: int, n_items: int) -> np.ndarray:
    """Assign each item (group) a split id via largest-deficit apportionment.

    Fractional debt carries across strata so tiny strata alternate which split
    they feed, keeping global counts ~ n*ratios and spreading rare extremes.
    """

    rng = np.random.default_rng(seed)
    assign = np.full(n_items, -1, dtype=np.int64)
    deficit = np.zeros(len(ratios), dtype=float)
    for stratum in sorted(strata, key=lambda s: (s.size, int(s[0]))):
        members = stratum.copy()
        rng.shuffle(members)
        for gi in members:
            deficit += ratios
            split = int(np.argmax(deficit))
            deficit[split] -= 1.0
            assign[int(gi)] = split
    return assign


def _summary(name: str, idx: np.ndarray, absres: np.ndarray, ext: np.ndarray, group_id: np.ndarray) -> None:
    print(f'  {name}: n={len(idx)} groups={len(np.unique(group_id[idx]))} '
          f'extreme(|res|>0.025)={int(ext[idx].sum())} '
          f'max|res|={absres[idx].max():.4f} mean|res|={absres[idx].mean():.4f} '
          f'p95|res|={np.percentile(absres[idx],95):.4f}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ratios', type=float, nargs=3, default=(0.64, 0.16, 0.20))
    parser.add_argument('--resid-bins', type=float, nargs='+', default=(0.5, 0.85, 0.97))
    parser.add_argument('--intensity-bins', type=float, nargs='+', default=(0.5, 0.85))
    parser.add_argument('--tail-fraction', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default='data1/balanced_split.npz')
    args = parser.parse_args()

    hp = HyperParameters()
    d = load_mrf_data(hp.data_path, split_override_path=None)
    X, Y = d['X'], d['Y']
    n = X.shape[0]
    absres = compute_abs_residual(Y, args.tail_fraction)
    arias = arias_intensity(X, hp.dt)
    group_id = build_motion_groups(X)
    n_groups = int(group_id.max()) + 1

    ratios = np.asarray(args.ratios, dtype=float)
    ratios = ratios / ratios.sum()
    strata, edges = build_group_strata(
        group_id, absres, arias, tuple(args.resid_bins), tuple(args.intensity_bins))
    group_split = streaming_allocate(strata, ratios, args.seed, n_items=n_groups)
    sample_split = group_split[group_id]

    train_idx = np.where(sample_split == 0)[0].astype(np.int64)
    val_idx = np.where(sample_split == 1)[0].astype(np.int64)
    test_idx = np.where(sample_split == 2)[0].astype(np.int64)
    assert len(train_idx) + len(val_idx) + len(test_idx) == n

    # No base motion may cross splits.
    for a, b in [(train_idx, val_idx), (train_idx, test_idx), (val_idx, test_idx)]:
        assert not (set(group_id[a]) & set(group_id[b])), 'group leakage across splits!'

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)

    ext = absres > 0.025
    print(f'Saved {args.out}: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} '
          f'(groups={n_groups}, no leakage)')
    print(f'group |residual| bin edges (q{args.resid_bins}): {np.round(edges,4)} total extreme={int(ext.sum())}')
    _summary('train', train_idx, absres, ext, group_id)
    _summary('val', val_idx, absres, ext, group_id)
    _summary('test', test_idx, absres, ext, group_id)


if __name__ == '__main__':
    main()
