"""Build a train/val/test split stratified by cluster AND residual magnitude.

The original split was stratified only on the 7 ground-motion intensity/shape
features (via K-means clusters). But the permanent residual drift is a strongly
nonlinear function of the waveform, so balancing the inputs left the *output*
(residual) badly imbalanced: of 32 extreme-residual samples (|res|>0.025),
9 fell in train, 0 in val, 23 in test. The model barely saw extreme residuals
in training and never in validation, so it could not generalize to them.

This script re-splits using strata = (cluster_id x |residual| bin), so every
split receives a proportional share of the extreme-residual samples. Stratifying
on the target for splitting is standard practice and is not leakage: the model
never sees test targets during training.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from config import HyperParameters
from training.data import load_cluster_assignments, load_mrf_data


def largest_remainder(n: int, ratios: np.ndarray) -> np.ndarray:
    """Allocate n items into len(ratios) bins as close to ratios as possible."""

    raw = n * ratios
    base = np.floor(raw).astype(int)
    leftover = n - base.sum()
    if leftover > 0:
        order = np.argsort(-(raw - base))
        for i in range(leftover):
            base[order[i % len(order)]] += 1
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ratios', type=float, nargs=3, default=(0.70, 0.15, 0.15),
                        help='train/val/test fractions')
    parser.add_argument('--resid-bins', type=float, nargs='+', default=(0.5, 0.85),
                        help='quantiles of |residual| that separate magnitude bins')
    parser.add_argument('--tail-fraction', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default='data1/balanced_split.npz')
    args = parser.parse_args()

    hp = HyperParameters()
    d = load_mrf_data(hp.data_path)
    Y = d['Y']
    n = Y.shape[0]
    T = Y.shape[1]
    t0 = int(T * (1.0 - args.tail_fraction))
    resid = Y[:, t0:, :].mean(axis=1).mean(axis=1)
    absres = np.abs(resid)
    clusters = load_cluster_assignments(hp.cluster_assignment_path, n_samples=n)

    edges = np.quantile(absres, list(args.resid_bins))
    resid_bin = np.digitize(absres, edges)  # 0..len(bins)

    ratios = np.asarray(args.ratios, dtype=float)
    ratios = ratios / ratios.sum()
    rng = np.random.default_rng(args.seed)

    train_idx, val_idx, test_idx = [], [], []
    for c in np.unique(clusters):
        for b in np.unique(resid_bin):
            stratum = np.where((clusters == c) & (resid_bin == b))[0]
            if stratum.size == 0:
                continue
            rng.shuffle(stratum)
            n_tr, n_va, n_te = largest_remainder(stratum.size, ratios)
            train_idx.extend(stratum[:n_tr].tolist())
            val_idx.extend(stratum[n_tr:n_tr + n_va].tolist())
            test_idx.extend(stratum[n_tr + n_va:].tolist())

    train_idx = np.array(sorted(train_idx), dtype=np.int64)
    val_idx = np.array(sorted(val_idx), dtype=np.int64)
    test_idx = np.array(sorted(test_idx), dtype=np.int64)
    assert len(set(train_idx) | set(val_idx) | set(test_idx)) == n, 'split must cover all samples'
    assert len(train_idx) + len(val_idx) + len(test_idx) == n, 'splits must be disjoint'

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)

    print(f'Saved {args.out}: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}')
    print(f'|residual| bin edges (q{args.resid_bins}): {np.round(edges,4)}')
    ext = absres > 0.025
    print('\nextreme |res|>0.025 distribution:')
    for nm, idx in [('train', train_idx), ('val', val_idx), ('test', test_idx)]:
        print(f'  {nm}: n={len(idx)} extreme={int(ext[idx].sum())} '
              f'max|res|={absres[idx].max():.4f} mean|res|={absres[idx].mean():.4f}')


if __name__ == '__main__':
    main()
