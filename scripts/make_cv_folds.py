"""Generate GROUP-AWARE 5-fold stratified CV splits for robust final evaluation.

Folds are assigned at the base-motion GROUP level (see make_balanced_split.py for
why: scaled siblings must never cross a split), stratified by
(majority cluster x group |residual| bin) via the streaming largest-deficit
apportioner, so every fold gets a proportional share of the rare high-residual
base motions. Each group -- hence each sample -- is held out (in test) exactly
once across the K runs, with no leakage.

For fold k: test = groups in fold k, val = groups in fold (k+1)%K, train = rest.
Writes data1/cv_fold{k}.npz with train_idx/val_idx/test_idx so each fold runs
through the normal pipeline via config.split_override_path.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from config import HyperParameters
from training.data import load_mrf_data
from scripts.make_balanced_split import (
    arias_intensity,
    build_group_strata,
    build_motion_groups,
    compute_abs_residual,
    streaming_allocate,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--resid-bins', type=float, nargs='+', default=(0.5, 0.85, 0.97))
    parser.add_argument('--intensity-bins', type=float, nargs='+', default=(0.5, 0.85))
    parser.add_argument('--tail-fraction', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out-dir', type=str, default='data1')
    args = parser.parse_args()

    hp = HyperParameters()
    d = load_mrf_data(hp.data_path, split_override_path=None)
    X, Y = d['X'], d['Y']
    n = X.shape[0]
    absres = compute_abs_residual(Y, args.tail_fraction)
    arias = arias_intensity(X, hp.dt)
    ext = absres > 0.025
    group_id = build_motion_groups(X)
    n_groups = int(group_id.max()) + 1

    strata, edges = build_group_strata(
        group_id, absres, arias, tuple(args.resid_bins), tuple(args.intensity_bins))
    ratios = np.full(args.folds, 1.0 / args.folds)
    group_fold = streaming_allocate(strata, ratios, args.seed, n_items=n_groups)
    fold_id = group_fold[group_id]

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(os.path.join(args.out_dir, 'cv_folds.npz'), fold_id=fold_id, group_id=group_id)

    print(f'{args.folds}-fold GROUP CV | edges {np.round(edges,4)} | groups={n_groups} | total extreme={int(ext.sum())}')
    for k in range(args.folds):
        test_idx = np.where(fold_id == k)[0].astype(np.int64)
        val_idx = np.where(fold_id == (k + 1) % args.folds)[0].astype(np.int64)
        train_idx = np.where(~np.isin(fold_id, [k, (k + 1) % args.folds]))[0].astype(np.int64)
        assert len(train_idx) + len(val_idx) + len(test_idx) == n
        for a, b in [(train_idx, val_idx), (train_idx, test_idx), (val_idx, test_idx)]:
            assert not (set(group_id[a]) & set(group_id[b])), 'group leakage in fold!'
        out = os.path.join(args.out_dir, f'cv_fold{k}.npz')
        np.savez(out, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
        print(f'  fold{k}: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} '
              f'| test_groups={len(np.unique(group_id[test_idx]))} test_extreme={int(ext[test_idx].sum())}')

    covered = np.concatenate([np.where(fold_id == k)[0] for k in range(args.folds)])
    assert len(np.unique(covered)) == n
    print('OK: each sample (and group) held out exactly once, no leakage.')


if __name__ == '__main__':
    main()
