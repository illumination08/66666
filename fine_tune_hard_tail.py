from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import HyperParameters
from losses.displacement_loss import DisplacementLoss
from models.ms_phylstm import MSPhyLSTM
from training.data import (
    MRFDataset,
    apply_input_normalization,
    build_input_normalizer,
    load_cluster_assignments,
    load_mrf_data,
)
from training.engine import MSPhyLSTMTrainer, resolve_device, sync_device_if_needed
from training.evaluation import (
    build_cluster_metric_groups,
    build_p0_metric_groups,
    build_sample_diagnostics,
    compute_hard_aware_selection_score,
    compute_tail_diagnostics,
    evaluate_predictions,
    print_and_save_evaluation_report,
    save_sample_diagnostics_csv,
    slice_metric_dict_by_indices,
    summarize_metric_group,
    summarize_p0_metric_groups,
)
from training.visualization import save_ranked_prediction_plots
from utils.metrics import evaluate_batch_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Fine-tune baseline on hard tail response samples.')
    parser.add_argument(
        '--checkpoint',
        default='figures/2026-06-28_20-45-07/best_model.pth',
        help='Baseline checkpoint to fine-tune from.',
    )
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--hard-cluster-weight', type=float, default=6.0)
    parser.add_argument('--tail-weight', type=float, default=4.0)
    parser.add_argument('--tail-percentile', type=float, default=75.0)
    parser.add_argument('--output-dir', default=None)
    return parser.parse_args()


def build_model(hp: HyperParameters) -> MSPhyLSTM:
    return MSPhyLSTM(
        n_floors=hp.n_dof,
        event_local_dim=hp.event_local_dim,
        event_global_dim=hp.event_global_dim,
        event_raw_dim=hp.event_raw_dim,
        event_patch_len=hp.event_patch_len,
        event_stride=hp.event_stride,
        event_transformer_model_dim=hp.event_transformer_model_dim,
        event_transformer_heads=hp.event_transformer_heads,
        event_transformer_layers=hp.event_transformer_layers,
        event_transformer_ff_dim=hp.event_transformer_ff_dim,
        event_conv_hidden_dim=hp.event_conv_hidden_dim,
        physics_state_dim=hp.physics_state_dim if hp.use_physics_state_features else 0,
        physics_state_proj_dim=hp.physics_state_proj_dim if hp.use_physics_state_features else 0,
        lstm_hidden_size=hp.lstm_hidden_size,
        lstm_num_layers=hp.lstm_num_layers,
        response_ffn_hidden_dim=hp.response_ffn_hidden_dim,
        use_slow_state_branch=hp.use_slow_state_branch,
        slow_state_dim=hp.slow_state_dim,
        use_physics_state_in_fast=hp.use_physics_state_in_fast,
        dropout=hp.model_dropout,
        activation=hp.model_activation,
    )


def last_excitation_index(ag: np.ndarray) -> int:
    abs_ag = np.abs(ag)
    threshold = max(0.02 * float(np.max(abs_ag)), 0.5)
    active = np.flatnonzero(abs_ag > threshold)
    return int(active[-1]) if active.size else 0


def tail_rms_values(X_raw: np.ndarray, Y: np.ndarray, indices: np.ndarray, dt: float) -> np.ndarray:
    values = np.zeros(len(indices), dtype=np.float64)
    delay_steps = int(round(2.0 / dt))
    for local_idx, global_idx in enumerate(indices):
        last_idx = last_excitation_index(X_raw[global_idx])
        tail_start = min(last_idx + delay_steps, Y.shape[1] - 10)
        values[local_idx] = float(np.sqrt(np.mean(Y[global_idx, tail_start:, :] ** 2)))
    return values


def build_hard_tail_weights(
    *,
    X_raw: np.ndarray,
    Y: np.ndarray,
    train_idx: np.ndarray,
    cluster_ids_all: np.ndarray,
    hp: HyperParameters,
    hard_cluster_weight: float,
    tail_weight: float,
    tail_percentile: float,
) -> tuple[np.ndarray, dict[str, float]]:
    weights = np.ones(len(train_idx), dtype=np.float32)
    cluster_ids = cluster_ids_all[train_idx]
    hard_cluster_mask = np.isin(cluster_ids, np.asarray(hp.hard_cluster_ids, dtype=np.int64))
    anomaly_mask = np.isin(train_idx, np.asarray(hp.anomaly_global_indices, dtype=np.int64))

    train_tail_rms = tail_rms_values(X_raw, Y, train_idx, hp.dt)
    tail_threshold = float(np.percentile(train_tail_rms, tail_percentile))
    hard_tail_mask = train_tail_rms >= tail_threshold

    weights[hard_cluster_mask & ~anomaly_mask] = np.maximum(
        weights[hard_cluster_mask & ~anomaly_mask],
        float(hard_cluster_weight),
    )
    weights[hard_tail_mask & ~anomaly_mask] = np.maximum(
        weights[hard_tail_mask & ~anomaly_mask],
        float(tail_weight),
    )
    weights[hard_cluster_mask & hard_tail_mask & ~anomaly_mask] = np.maximum(
        weights[hard_cluster_mask & hard_tail_mask & ~anomaly_mask],
        float(hard_cluster_weight + tail_weight),
    )

    summary = {
        'tail_threshold': tail_threshold,
        'hard_cluster_count': float(np.sum(hard_cluster_mask & ~anomaly_mask)),
        'hard_tail_count': float(np.sum(hard_tail_mask & ~anomaly_mask)),
        'combined_count': float(np.sum(hard_cluster_mask & hard_tail_mask & ~anomaly_mask)),
        'mean_weight': float(np.mean(weights)),
    }
    return weights, summary


def tail_ratio_rows(results: dict, X_raw_test: np.ndarray, test_global_indices: np.ndarray, cluster_ids: np.ndarray, dt: float):
    true = results['inter_u_true']
    pred = results['inter_u_pred']
    rows = []
    delay_steps = int(round(2.0 / dt))
    for sample_idx, global_idx in enumerate(test_global_indices):
        last_idx = last_excitation_index(X_raw_test[sample_idx])
        tail_start = min(last_idx + delay_steps, true.shape[1] - 10)
        true_rms = float(np.sqrt(np.mean(true[sample_idx, tail_start:, :] ** 2)))
        pred_rms = float(np.sqrt(np.mean(pred[sample_idx, tail_start:, :] ** 2)))
        ratio = pred_rms / true_rms if true_rms > 1e-12 else np.nan
        rows.append({
            'test_local_idx': sample_idx,
            'global_idx': int(global_idx),
            'cluster_id': int(cluster_ids[sample_idx]),
            'tail_start_sec': float(tail_start * dt),
            'true_tail_rms': true_rms,
            'pred_tail_rms': pred_rms,
            'pred_true_tail_rms_ratio': ratio,
        })
    return rows


def save_tail_ratio_csv(rows: list[dict], save_path: str) -> dict[str, float]:
    fieldnames = list(rows[0].keys()) if rows else []
    with open(save_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    ratios = np.asarray([row['pred_true_tail_rms_ratio'] for row in rows], dtype=np.float64)
    return {
        'tail_ratio_mean': float(np.nanmean(ratios)),
        'tail_ratio_median': float(np.nanmedian(ratios)),
        'tail_ratio_p10': float(np.nanpercentile(ratios, 10)),
        'tail_ratio_under_0p3_count': int(np.sum(ratios < 0.3)),
    }


def evaluate_and_save(
    *,
    model: MSPhyLSTM,
    test_loader: DataLoader,
    device: str,
    data: dict,
    X_raw_test: np.ndarray,
    test_idx: np.ndarray,
    test_cluster_ids: np.ndarray,
    hp: HyperParameters,
    experiment_dir: str,
) -> dict[str, float]:
    results = evaluate_predictions(
        model,
        test_loader,
        device,
        target_scale=None,
        diagnostics_enabled=hp.enable_model_diagnostics,
    )
    all_metrics = evaluate_batch_metrics(results, dt=data['dt'])
    metric_groups = build_p0_metric_groups(all_metrics, test_idx, hp.anomaly_global_indices)
    group_summaries = summarize_p0_metric_groups(metric_groups)
    cluster_groups = build_cluster_metric_groups(
        all_metrics,
        test_idx,
        test_cluster_ids,
        hp.hard_cluster_ids,
        exclude_global_indices=hp.anomaly_global_indices,
    )
    cluster_summaries = {
        name: summarize_metric_group(metrics)
        for name, metrics in cluster_groups.items()
    }
    sample_diagnostics = build_sample_diagnostics(
        results,
        all_metrics,
        test_idx,
        cluster_ids=test_cluster_ids,
    )
    main_mask = ~np.isin(test_idx, np.asarray(hp.anomaly_global_indices, dtype=np.int64))
    tail_diagnostics = compute_tail_diagnostics(
        sample_diagnostics,
        hard_k=hp.hardest_k,
        candidate_mask=main_mask,
    )
    worst_order = tail_diagnostics['hardest_order']
    worst_top_metrics = slice_metric_dict_by_indices(all_metrics, worst_order[:hp.hardest_k])
    worst_top_summary = summarize_metric_group(worst_top_metrics)
    selection_score = compute_hard_aware_selection_score(
        all_metrics,
        test_idx,
        test_cluster_ids,
        anomaly_global_indices=hp.anomaly_global_indices,
        hard_cluster_ids=hp.hard_cluster_ids,
        hard_k=hp.hardest_k,
        main_weight=hp.select_main_weight,
        hard_cluster_weight=hp.select_hard_cluster_weight,
        hardest_k_weight=hp.select_hardest_k_weight,
    )
    print_and_save_evaluation_report(
        save_path=os.path.join(experiment_dir, 'evaluation_summary.txt'),
        group_summaries=group_summaries,
        cluster_summaries=cluster_summaries,
        worst_top_summary=worst_top_summary,
        sample_diagnostics=sample_diagnostics,
        worst_order=worst_order,
        tail_diagnostics=tail_diagnostics,
        selection_score=selection_score,
        top_k=hp.hardest_k,
    )
    save_sample_diagnostics_csv(sample_diagnostics, os.path.join(experiment_dir, 'sample_diagnostics.csv'))
    save_ranked_prediction_plots(
        results=results,
        composite_scores=sample_diagnostics['composite'],
        time_axis=data['time'],
        global_indices=test_idx,
        experiment_dir=experiment_dir,
        best_top_k=3,
        worst_top_k=10,
        raw_ag=X_raw_test,
        ranking_indices=worst_order,
    )
    tail_rows = tail_ratio_rows(results, X_raw_test, test_idx, test_cluster_ids, hp.dt)
    tail_summary = save_tail_ratio_csv(tail_rows, os.path.join(experiment_dir, 'tail_ratio_diagnostics.csv'))
    return {
        'selection_score': selection_score['score'],
        'main_score': selection_score['main_overall_score'],
        'hard_cluster_score': selection_score['hard_cluster_score'],
        'hardest_k_score': selection_score['hardest_k_score'],
        **tail_summary,
    }


def main() -> None:
    args = parse_args()
    hp = HyperParameters()
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(hp.random_seed)
    np.random.seed(hp.random_seed)

    device = resolve_device()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    experiment_dir = args.output_dir or os.path.join('figures', f'{timestamp}_hard_tail_finetune')
    os.makedirs(experiment_dir, exist_ok=True)
    print(f'Created fine-tune directory: {experiment_dir}')
    print(f'Using device: {device}')
    print(f'Loading checkpoint: {args.checkpoint}')

    data = load_mrf_data(hp.data_path)
    X_raw = data['X']
    Y = data['Y']
    physics_state = data.get('physics_state')
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    test_idx = data['test_idx']
    cluster_ids_all = load_cluster_assignments(hp.cluster_assignment_path, X_raw.shape[0])

    normalizer = build_input_normalizer(X_raw[train_idx], percentile=hp.normalization_percentile)
    X = apply_input_normalization(X_raw, normalizer)
    train_weights, weight_summary = build_hard_tail_weights(
        X_raw=X_raw,
        Y=Y,
        train_idx=train_idx,
        cluster_ids_all=cluster_ids_all,
        hp=hp,
        hard_cluster_weight=args.hard_cluster_weight,
        tail_weight=args.tail_weight,
        tail_percentile=args.tail_percentile,
    )
    print('Fine-tune weight summary:', weight_summary)

    train_dataset = MRFDataset(
        X[train_idx],
        Y[train_idx],
        sample_weight=train_weights,
        physics_state=physics_state[train_idx] if physics_state is not None else None,
    )
    val_dataset = MRFDataset(
        X[val_idx],
        Y[val_idx],
        physics_state=physics_state[val_idx] if physics_state is not None else None,
    )
    test_dataset = MRFDataset(
        X[test_idx],
        Y[test_idx],
        physics_state=physics_state[test_idx] if physics_state is not None else None,
    )

    loader_kwargs = {'pin_memory': torch.cuda.is_available()}
    train_loader = DataLoader(train_dataset, batch_size=hp.train_batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=hp.val_batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=hp.test_batch_size, shuffle=False, **loader_kwargs)

    model = build_model(hp).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    loss_fn = DisplacementLoss(
        lambda_inter_u=hp.loss_inter_u_weight,
        use_freq_loss=hp.enable_freq_loss,
        lambda_freq_inter_u=hp.loss_freq_inter_u_weight,
        freq_loss_type=hp.freq_loss_type,
        freq_spectrum_type=hp.freq_spectrum_type,
        lambda_slow_state_norm=hp.loss_slow_state_norm_weight,
    )
    trainer = MSPhyLSTMTrainer(model=model, loss_fn=loss_fn, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_score = float('-inf')
    best_path = os.path.join(experiment_dir, 'best_model.pth')
    history_rows = []
    val_cluster_ids = cluster_ids_all[val_idx]

    print(f'Starting hard-tail fine-tune ({args.epochs} epochs)...')
    for epoch in range(1, args.epochs + 1):
        sync_device_if_needed(device)
        epoch_start = time.perf_counter()
        train_losses = trainer.train_epoch(train_loader, optimizer, epoch=epoch - 1)
        val_losses = trainer.validate(val_loader, epoch=epoch - 1)
        selection = compute_hard_aware_selection_score(
            evaluate_batch_metrics(
                evaluate_predictions(model, val_loader, device, diagnostics_enabled=False),
                dt=data['dt'],
            ),
            val_idx,
            val_cluster_ids,
            anomaly_global_indices=hp.anomaly_global_indices,
            hard_cluster_ids=hp.hard_cluster_ids,
            hard_k=hp.hardest_k,
            main_weight=hp.select_main_weight,
            hard_cluster_weight=hp.select_hard_cluster_weight,
            hardest_k_weight=hp.select_hardest_k_weight,
        )
        sync_device_if_needed(device)
        epoch_time = time.perf_counter() - epoch_start
        if selection['score'] > best_score:
            best_score = selection['score']
            torch.save(model.state_dict(), best_path)
        row = {
            'epoch': epoch,
            'train_loss': train_losses['total_loss'],
            'val_loss': val_losses['total_loss'],
            'val_select_score': selection['score'],
            'val_hard_cluster_score': selection['hard_cluster_score'],
            'val_hardest_k_score': selection['hardest_k_score'],
            'best_score': best_score,
            'lr': args.lr,
            'epoch_time': epoch_time,
        }
        history_rows.append(row)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"TrainLoss={row['train_loss']:.4e} | "
            f"ValLoss={row['val_loss']:.4e} | "
            f"ValScore={row['val_select_score']:.6f} | "
            f"HardCluster={row['val_hard_cluster_score']:.6f} | "
            f"HardestK={row['val_hardest_k_score']:.6f} | "
            f"Best={best_score:.6f} | "
            f"EpochTime={epoch_time:.2f}s"
        )

    with open(os.path.join(experiment_dir, 'fine_tune_history.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    print(f'Loading best fine-tuned checkpoint: {best_path}')
    model.load_state_dict(torch.load(best_path, map_location=device))
    summary = evaluate_and_save(
        model=model,
        test_loader=test_loader,
        device=device,
        data=data,
        X_raw_test=X_raw[test_idx],
        test_idx=test_idx,
        test_cluster_ids=cluster_ids_all[test_idx],
        hp=hp,
        experiment_dir=experiment_dir,
    )
    with open(os.path.join(experiment_dir, 'fine_tune_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f'checkpoint: {args.checkpoint}\n')
        f.write(f'epochs: {args.epochs}\n')
        f.write(f'lr: {args.lr}\n')
        f.write(f'weight_summary: {weight_summary}\n')
        f.write(f'evaluation_summary: {summary}\n')
    print('Fine-tune evaluation summary:', summary)


if __name__ == '__main__':
    main()
