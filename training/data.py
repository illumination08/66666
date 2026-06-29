import csv
import os
from typing import Dict, Optional

import h5py
import mat73
import numpy as np
import torch
from torch.utils.data import Dataset


class MRFDataset(Dataset):
    """Dataset wrapper for ground motion, targets, and optional physics states."""

    def __init__(
        self,
        ag: np.ndarray,
        inter_u: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        physics_state: Optional[np.ndarray] = None,
    ):
        self.ag = torch.tensor(ag, dtype=torch.float32)
        if self.ag.dim() == 2:
            self.ag = self.ag.unsqueeze(-1)
        self.inter_u = torch.tensor(inter_u, dtype=torch.float32)
        self.physics_state = None
        if physics_state is not None:
            self.physics_state = torch.tensor(physics_state, dtype=torch.float32)
        if sample_weight is None:
            sample_weight = np.ones(self.ag.shape[0], dtype=np.float32)
        self.sample_weight = torch.tensor(sample_weight, dtype=torch.float32)

    def __len__(self):
        return self.ag.shape[0]

    def __getitem__(self, idx):
        item = {
            'ag': self.ag[idx],
            'inter_u': self.inter_u[idx],
            'sample_weight': self.sample_weight[idx],
        }
        if self.physics_state is not None:
            item['physics_state'] = self.physics_state[idx]
        return item


def build_input_normalizer(
    X_train: np.ndarray,
    percentile: float = 95.0,
) -> Dict[str, np.ndarray]:
    """Estimate a robust input scale from per-sample peak acceleration."""

    input_peak = np.max(np.abs(X_train), axis=1)
    input_scale = np.percentile(input_peak, percentile).astype(np.float64)
    input_scale = np.maximum(input_scale, np.float64(1e-6))
    return {
        'input_scale': np.float64(input_scale),
        'target_scale': np.ones(1, dtype=np.float64),
        'percentile': float(percentile),
    }


def apply_input_normalization(
    X: np.ndarray,
    normalizer: Dict[str, np.ndarray],
) -> np.ndarray:
    """Apply the fitted input normalization to the full dataset."""

    return (X / normalizer['input_scale']).astype(np.float64)


def load_mrf_data(filepath: str, split_override_path: Optional[str] = None) -> Dict:
    """Load the MATLAB dataset and convert split indices to zero-based arrays.

    If ``split_override_path`` points to an existing .npz file containing
    zero-based ``train_idx``/``val_idx``/``test_idx`` arrays, that split is used
    instead of the trainInd/valInd/testInd stored in the .mat file.
    """

    mat = mat73.loadmat(filepath)
    X = mat['input_tf'].astype(np.float64)
    Y = mat['target_tf'].astype(np.float64)
    physics_state = mat.get('physics_state_tf')
    if physics_state is not None:
        physics_state = physics_state.astype(np.float64)

    if split_override_path and os.path.exists(split_override_path):
        split = np.load(split_override_path)
        train_idx = split['train_idx'].astype(np.int64)
        val_idx = split['val_idx'].astype(np.int64)
        test_idx = split['test_idx'].astype(np.int64)
    else:
        train_raw = mat.get('trainInd')
        val_raw = mat.get('valInd')
        test_raw = mat.get('testInd')
        if train_raw is None or val_raw is None or test_raw is None:
            with h5py.File(filepath, 'r') as f:
                train_raw = np.array(f['trainInd'])
                val_raw = np.array(f['valInd'])
                test_raw = np.array(f['testInd'])

        train_idx = np.asarray(train_raw).squeeze().astype(np.int64) - 1
        val_idx = np.asarray(val_raw).squeeze().astype(np.int64) - 1
        test_idx = np.asarray(test_raw).squeeze().astype(np.int64) - 1

    dt = 0.02
    seq_len = X.shape[1]
    data = {
        'X': X,
        'Y': Y,
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
        'dt': dt,
        'time': np.arange(seq_len, dtype=np.float64) * dt,
        'seq_len': seq_len,
        'n_dof': Y.shape[-1],
    }
    if physics_state is not None:
        data['physics_state'] = physics_state
    return data


def load_cluster_assignments(filepath: str, n_samples: int) -> np.ndarray:
    """Load per-sample cluster ids used for hard-sample evaluation and weighting."""

    cluster_ids = np.full(int(n_samples), -1, dtype=np.int64)
    with open(filepath, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            global_idx = int(row['global_idx_0based'])
            if 0 <= global_idx < n_samples:
                cluster_ids[global_idx] = int(row['cluster_id'])
    return cluster_ids
