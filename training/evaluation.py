import csv
import os
from typing import Dict, List, Optional

import numpy as np
import torch


def _safe_corrcoef(x: np.ndarray, y: np.ndarray) -> float:
    """Compute correlation and return 0 for degenerate signals."""

    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x_std < 1e-12 or y_std < 1e-12:
        return 0.0
    value = float(np.corrcoef(x, y)[0, 1])
    if np.isnan(value):
        return 0.0
    return value


def _compute_per_story_corr(true_value: np.ndarray, pred_value: np.ndarray) -> np.ndarray:
    """Compute per-sample, per-story correlation."""

    n_samples, _, n_story = true_value.shape
    corr = np.zeros((n_samples, n_story), dtype=np.float64)
    for sample_idx in range(n_samples):
        for story_idx in range(n_story):
            corr[sample_idx, story_idx] = _safe_corrcoef(
                true_value[sample_idx, :, story_idx],
                pred_value[sample_idx, :, story_idx],
            )
    return corr


def _compute_per_story_r2(true_value: np.ndarray, pred_value: np.ndarray) -> np.ndarray:
    """Compute per-sample, per-story R2 along the time axis."""

    residual = np.sum((pred_value - true_value) ** 2, axis=1)
    centered = true_value - np.mean(true_value, axis=1, keepdims=True)
    total = np.sum(centered ** 2, axis=1)
    total = np.maximum(total, 1e-12)
    return 1.0 - residual / total


def _append_diag_array(store: Dict[str, list[np.ndarray]], key: str, value: torch.Tensor) -> None:
    """Append one diagnostics tensor batch to a numpy-backed store."""

    store.setdefault(key, []).append(value.detach().cpu().numpy())


def _rms_reduce(x: torch.Tensor) -> torch.Tensor:
    """Reduce all non-batch dimensions into one RMS value per sample."""

    reduce_dims = tuple(range(1, x.dim()))
    return torch.sqrt(torch.mean(x ** 2, dim=reduce_dims))


def _collect_batch_model_diagnostics(
    outputs: Dict[str, torch.Tensor],
    store: Dict[str, list[np.ndarray]],
) -> None:
    """Collect model-internal feature magnitudes for diagnostics exports."""

    event_feature = outputs['event_feature']
    shared_h = outputs['shared_h']
    floor_feature = outputs['floor_feature']

    _append_diag_array(store, 'event_feature_rms', _rms_reduce(event_feature).unsqueeze(-1))
    _append_diag_array(store, 'shared_h_rms', _rms_reduce(shared_h).unsqueeze(-1))
    _append_diag_array(store, 'floor_feature_rms', _rms_reduce(floor_feature).unsqueeze(-1))
    if 'inter_u_base' in outputs:
        _append_diag_array(store, 'inter_u_base', outputs['inter_u_base'])
        _append_diag_array(store, 'inter_u_base_rms', _rms_reduce(outputs['inter_u_base']).unsqueeze(-1))


def evaluate_predictions(
    model,
    test_loader,
    device,
    target_scale: Optional[np.ndarray] = None,
    velocity_scale: Optional[np.ndarray] = None,
    diagnostics_enabled: bool = False,
):
    """Run inference and return predictions, correlations, and optional diagnostics."""

    model.eval()
    all_u_true = []
    all_u_pred = []
    all_v_true = []
    all_v_pred = []
    all_u_base = []
    model_diag_store: Dict[str, list[np.ndarray]] = {}

    with torch.inference_mode():
        for batch in test_loader:
            ag = batch['ag'].to(device)
            physics_state = batch.get('physics_state')
            if physics_state is not None:
                physics_state = physics_state.to(device)
            outputs = model(
                ag,
                physics_state=physics_state,
                return_diagnostics=diagnostics_enabled,
            )
            all_u_true.append(batch['inter_u'].cpu().numpy())
            all_u_pred.append(outputs['inter_u'].cpu().numpy())
            all_v_true.append(batch['inter_v'].cpu().numpy())
            all_v_pred.append(outputs['inter_v'].cpu().numpy())
            all_u_base.append(outputs['inter_u_base'].cpu().numpy())

            if diagnostics_enabled and 'event_feature' in outputs:
                _collect_batch_model_diagnostics(outputs, model_diag_store)

    inter_u_true = np.concatenate(all_u_true, axis=0)
    inter_u_pred = np.concatenate(all_u_pred, axis=0)
    inter_v_true = np.concatenate(all_v_true, axis=0)
    inter_v_pred = np.concatenate(all_v_pred, axis=0)
    inter_u_base = np.concatenate(all_u_base, axis=0)

    if target_scale is not None:
        scale = np.asarray(target_scale, dtype=np.float64).reshape(1, 1, -1)
        inter_u_true = inter_u_true * scale
        inter_u_pred = inter_u_pred * scale
        inter_u_base = inter_u_base * scale
    if velocity_scale is not None:
        scale = np.asarray(velocity_scale, dtype=np.float64).reshape(1, 1, -1)
        inter_v_true = inter_v_true * scale
        inter_v_pred = inter_v_pred * scale

    u_per_story_corr = _compute_per_story_corr(inter_u_true, inter_u_pred)
    v_per_story_corr = _compute_per_story_corr(inter_v_true, inter_v_pred)

    results = {
        'inter_u_true': inter_u_true,
        'inter_u_pred': inter_u_pred,
        'inter_v_true': inter_v_true,
        'inter_v_pred': inter_v_pred,
        'inter_u_base': inter_u_base,
        'inter_u_correlations': u_per_story_corr.mean(axis=1),
        'inter_u_corr_per_story': u_per_story_corr,
        'inter_v_correlations': v_per_story_corr.mean(axis=1),
        'inter_v_corr_per_story': v_per_story_corr,
    }

    if model_diag_store:
        model_diagnostics = {
            key: np.concatenate(value, axis=0) for key, value in model_diag_store.items()
        }
        model_diagnostics['inter_u_base_corr_per_story'] = _compute_per_story_corr(
            inter_u_true,
            inter_u_base,
        )
        model_diagnostics['inter_u_base_r2_per_story'] = _compute_per_story_r2(
            inter_u_true,
            inter_u_base,
        )
        results['model_diagnostics'] = model_diagnostics

    return results


def summarize_model_diagnostics(results: Dict) -> Dict[str, float]:
    """Summarize model diagnostics into one mean value per diagnostic signal."""

    diagnostics = results.get('model_diagnostics')
    if not diagnostics:
        return {}

    return {
        'event_feature_rms_mean': float(np.mean(diagnostics['event_feature_rms'])),
        'shared_h_rms_mean': float(np.mean(diagnostics['shared_h_rms'])),
        'floor_feature_rms_mean': float(np.mean(diagnostics['floor_feature_rms'])),
        'inter_u_base_rms_mean': float(np.mean(diagnostics['inter_u_base_rms'])),
        'inter_u_base_corr_mean': float(np.mean(diagnostics['inter_u_base_corr_per_story'])),
        'inter_u_base_r2_mean': float(np.mean(diagnostics['inter_u_base_r2_per_story'])),
    }


def save_model_diagnostics_summary(summary: Dict[str, float], save_path: str) -> None:
    """Save aggregate model diagnostics if diagnostics are available."""

    if not summary:
        return

    lines = ['Model Diagnostics Summary', '=' * 60]
    for key, value in summary.items():
        lines.append(f'{key}: {value:.6f}')
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def save_model_diagnostics_csv(results: Dict, test_global_indices: np.ndarray, save_path: str) -> None:
    """Save per-sample model diagnostics for later failure analysis."""

    diagnostics = results.get('model_diagnostics')
    if not diagnostics:
        return

    n_samples = len(test_global_indices)
    n_story = diagnostics['inter_u_base_corr_per_story'].shape[1]
    fieldnames = [
        'test_local_idx',
        'global_idx',
        'event_feature_rms',
        'shared_h_rms',
        'floor_feature_rms',
        'inter_u_base_rms',
        'inter_u_base_corr_mean',
        'inter_u_base_r2_mean',
    ]
    for story_idx in range(n_story):
        fieldnames.extend([
            f'story{story_idx + 1}_inter_u_base_corr',
            f'story{story_idx + 1}_inter_u_base_r2',
        ])

    with open(save_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample_idx in range(n_samples):
            row = {
                'test_local_idx': sample_idx,
                'global_idx': int(test_global_indices[sample_idx]),
                'event_feature_rms': float(diagnostics['event_feature_rms'][sample_idx, 0]),
                'shared_h_rms': float(diagnostics['shared_h_rms'][sample_idx, 0]),
                'floor_feature_rms': float(diagnostics['floor_feature_rms'][sample_idx, 0]),
                'inter_u_base_rms': float(diagnostics['inter_u_base_rms'][sample_idx, 0]),
                'inter_u_base_corr_mean': float(np.mean(diagnostics['inter_u_base_corr_per_story'][sample_idx])),
                'inter_u_base_r2_mean': float(np.mean(diagnostics['inter_u_base_r2_per_story'][sample_idx])),
            }
            for story_idx in range(n_story):
                row[f'story{story_idx + 1}_inter_u_base_corr'] = float(
                    diagnostics['inter_u_base_corr_per_story'][sample_idx, story_idx]
                )
                row[f'story{story_idx + 1}_inter_u_base_r2'] = float(
                    diagnostics['inter_u_base_r2_per_story'][sample_idx, story_idx]
                )
            writer.writerow(row)


def build_sample_diagnostics(
    results: Dict,
    all_metrics: Dict[str, np.ndarray],
    test_global_indices: np.ndarray,
    cluster_ids: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Build per-test-sample metrics used for ranking hard and easy cases."""

    n_samples = len(test_global_indices)
    u_per_story_corr = results['inter_u_corr_per_story']
    u_per_story_r2 = all_metrics['inter_u_r2_per_story']
    v_per_story_corr = results.get('inter_v_corr_per_story')
    v_per_story_r2 = all_metrics.get('inter_v_r2_per_story')
    if cluster_ids is None:
        cluster_ids = np.full(n_samples, -1, dtype=np.int64)

    if 'inter_v_composite' in all_metrics:
        composite = 0.5 * (
            np.asarray(all_metrics['inter_u_composite'], dtype=np.float64) +
            np.asarray(all_metrics['inter_v_composite'], dtype=np.float64)
        )
    else:
        composite = np.asarray(all_metrics['inter_u_composite'], dtype=np.float64)

    return {
        'test_local_idx': np.arange(n_samples, dtype=np.int64),
        'global_idx': test_global_indices.astype(np.int64),
        'cluster_id': np.asarray(cluster_ids, dtype=np.int64),
        'corr': results['inter_u_correlations'],
        'r2': all_metrics['inter_u_r2'],
        'rmse': all_metrics['inter_u_rmse'],
        'peak_error': all_metrics['inter_u_peak_error'],
        'composite': composite,
        'u_corr': results['inter_u_correlations'],
        'u_r2': all_metrics['inter_u_r2'],
        'u_rmse': all_metrics['inter_u_rmse'],
        'u_peak_error': all_metrics['inter_u_peak_error'],
        'u_composite': all_metrics['inter_u_composite'],
        'v_corr': results.get('inter_v_correlations', np.full(n_samples, np.nan)),
        'v_r2': all_metrics.get('inter_v_r2', np.full(n_samples, np.nan)),
        'v_rmse': all_metrics.get('inter_v_rmse', np.full(n_samples, np.nan)),
        'v_peak_error': all_metrics.get('inter_v_peak_error', np.full(n_samples, np.nan)),
        'v_composite': all_metrics.get('inter_v_composite', np.full(n_samples, np.nan)),
        'min_story_corr': np.min(u_per_story_corr, axis=1),
        'min_story_r2': np.min(u_per_story_r2, axis=1),
        'story1_corr': u_per_story_corr[:, 0],
        'story2_corr': u_per_story_corr[:, 1],
        'story3_corr': u_per_story_corr[:, 2],
        'story1_r2': u_per_story_r2[:, 0],
        'story2_r2': u_per_story_r2[:, 1],
        'story3_r2': u_per_story_r2[:, 2],
        'v_min_story_corr': np.min(v_per_story_corr, axis=1) if v_per_story_corr is not None else np.full(n_samples, np.nan),
        'v_min_story_r2': np.min(v_per_story_r2, axis=1) if v_per_story_r2 is not None else np.full(n_samples, np.nan),
    }


def compute_tail_diagnostics(
    sample_diagnostics: Dict[str, np.ndarray],
    hard_k: int = 10,
    candidate_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Summarize lower-tail quality over the candidate sample set."""

    composite = np.asarray(sample_diagnostics['composite'], dtype=np.float64)
    if candidate_mask is None:
        candidate_indices = np.arange(len(composite), dtype=np.int64)
    else:
        candidate_indices = np.flatnonzero(np.asarray(candidate_mask, dtype=bool))
        if candidate_indices.size == 0:
            candidate_indices = np.arange(len(composite), dtype=np.int64)
    hard_k = max(1, min(hard_k, int(candidate_indices.size)))
    candidate_composite = composite[candidate_indices]
    hardest_order = candidate_indices[np.argsort(candidate_composite)]
    hardest_k_indices = hardest_order[:hard_k]

    return {
        'corr_p5': float(np.percentile(sample_diagnostics['u_corr'][candidate_indices], 5)),
        'r2_p5': float(np.percentile(sample_diagnostics['u_r2'][candidate_indices], 5)),
        'rmse_p95': float(np.percentile(sample_diagnostics['u_rmse'][candidate_indices], 95)),
        'peak_error_p95': float(np.percentile(sample_diagnostics['u_peak_error'][candidate_indices], 95)),
        'composite_p5': float(np.percentile(composite[candidate_indices], 5)),
        'hardest_k_mean_corr': float(np.mean(sample_diagnostics['u_corr'][hardest_k_indices])),
        'hardest_k_mean_r2': float(np.mean(sample_diagnostics['u_r2'][hardest_k_indices])),
        'hardest_k_mean_composite': float(np.mean(composite[hardest_k_indices])),
        'hardest_order': hardest_order,
    }


def _slice_metric_dict(metrics: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Apply a sample mask to every metric array with a matching first dimension."""

    subset = {}
    for key, value in metrics.items():
        array = np.asarray(value)
        if array.shape and array.shape[0] == len(mask):
            subset[key] = array[mask]
        else:
            subset[key] = array
    return subset


def slice_metric_dict_by_indices(metrics: Dict[str, np.ndarray], indices: np.ndarray) -> Dict[str, np.ndarray]:
    """Take selected sample rows from all compatible metric arrays."""

    indices = np.asarray(indices, dtype=np.int64)
    max_index = int(indices.max()) if indices.size > 0 else -1
    subset = {}
    for key, value in metrics.items():
        array = np.asarray(value)
        if array.shape and array.shape[0] > max_index:
            subset[key] = array[indices]
        else:
            subset[key] = array
    return subset


def build_p0_metric_groups(
    all_metrics: Dict[str, np.ndarray],
    global_indices: np.ndarray,
    anomaly_global_indices: tuple[int, ...],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Split metrics into main, anomaly, and full groups."""

    global_indices = np.asarray(global_indices, dtype=np.int64)
    anomaly_indices = np.asarray(anomaly_global_indices, dtype=np.int64)
    if anomaly_indices.size == 0:
        anomaly_mask = np.zeros(len(global_indices), dtype=bool)
    else:
        anomaly_mask = np.isin(global_indices, anomaly_indices)
    main_mask = ~anomaly_mask

    return {
        'main': _slice_metric_dict(all_metrics, main_mask),
        'anomaly': _slice_metric_dict(all_metrics, anomaly_mask),
        'full': all_metrics,
    }


def build_cluster_metric_groups(
    all_metrics: Dict[str, np.ndarray],
    global_indices: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_ids_of_interest: tuple[int, ...],
    exclude_global_indices: tuple[int, ...] = (),
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build metric groups for hard clusters while excluding anomaly samples."""

    global_indices = np.asarray(global_indices, dtype=np.int64)
    cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
    excluded = np.asarray(exclude_global_indices, dtype=np.int64)
    base_mask = np.ones(len(global_indices), dtype=bool)
    if excluded.size > 0:
        base_mask &= ~np.isin(global_indices, excluded)

    groups = {}
    cluster_values = np.asarray(cluster_ids_of_interest, dtype=np.int64)
    for cluster_id in cluster_values:
        mask = base_mask & (cluster_ids == int(cluster_id))
        groups[f'cluster{int(cluster_id)}'] = _slice_metric_dict(all_metrics, mask)
    groups['cluster4_5'] = _slice_metric_dict(all_metrics, base_mask & np.isin(cluster_ids, cluster_values))
    return groups


def summarize_metric_group(metrics: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Reduce a metric group to counts and mean values."""

    composite = np.asarray(metrics.get('inter_u_composite', np.array([])))
    summary = {'count': int(composite.shape[0])}
    metric_keys = [
        'inter_u_corr',
        'inter_u_r2',
        'inter_u_rmse',
        'inter_u_mae',
        'inter_u_peak_error',
        'inter_u_spectral_rmse',
        'inter_u_composite',
        'inter_v_corr',
        'inter_v_r2',
        'inter_v_rmse',
        'inter_v_mae',
        'inter_v_peak_error',
        'inter_v_spectral_rmse',
        'inter_v_composite',
    ]
    for key in metric_keys:
        values = np.asarray(metrics.get(key, np.array([])), dtype=np.float64)
        summary[f'{key}_mean'] = float(np.mean(values)) if values.size > 0 else float('nan')
    u_values = np.asarray(metrics.get('inter_u_composite', np.array([])), dtype=np.float64)
    v_values = np.asarray(metrics.get('inter_v_composite', np.array([])), dtype=np.float64)
    if u_values.size > 0 and v_values.size == u_values.size:
        summary['mean_u_v_composite_mean'] = float(np.mean(0.5 * (u_values + v_values)))
    else:
        summary['mean_u_v_composite_mean'] = float('nan')
    return summary


def summarize_p0_metric_groups(
    metric_groups: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, float]]:
    """Summarize every named metric group."""

    return {
        group_name: summarize_metric_group(group_metrics)
        for group_name, group_metrics in metric_groups.items()
    }


def _append_metric_group(lines: List[str], title: str, summary: Dict[str, float]) -> None:
    """Append one formatted metric group to a report buffer."""

    lines.append(f'\n[{title}] n={int(summary["count"])}')
    if int(summary['count']) == 0:
        lines.append('  no samples')
        return
    lines.append(f"  U Corr mean:      {summary['inter_u_corr_mean']:.6f}")
    lines.append(f"  U R2 mean:        {summary['inter_u_r2_mean']:.6f}")
    lines.append(f"  U RMSE mean:      {summary['inter_u_rmse_mean']:.6f}")
    lines.append(f"  U Composite mean: {summary['inter_u_composite_mean']:.6f}")
    lines.append(f"  V Corr mean:      {summary['inter_v_corr_mean']:.6f}")
    lines.append(f"  V R2 mean:        {summary['inter_v_r2_mean']:.6f}")
    lines.append(f"  V RMSE mean:      {summary['inter_v_rmse_mean']:.6f}")
    lines.append(f"  V Composite mean: {summary['inter_v_composite_mean']:.6f}")
    lines.append(f"  U/V Composite:    {summary['mean_u_v_composite_mean']:.6f}")


def format_evaluation_report(
    *,
    group_summaries: Dict[str, Dict[str, float]],
    cluster_summaries: Dict[str, Dict[str, float]],
    worst_top_summary: Dict[str, float],
    sample_diagnostics: Dict[str, np.ndarray],
    worst_order: np.ndarray,
    tail_diagnostics: Dict[str, float],
    selection_score: Dict[str, float],
    top_k: int = 10,
) -> str:
    """Format the full test evaluation report."""

    lines = [
        '=' * 80,
        'Evaluation Summary',
        '=' * 80,
        'ranking_score: mean_u_v_composite; worst top-k excludes anomaly samples when caller provides a main mask.',
    ]

    for group_name, title in [
        ('full', 'full'),
        ('main', 'main_excluding_anomaly'),
        ('anomaly', 'anomaly'),
    ]:
        _append_metric_group(lines, title, group_summaries[group_name])

    for group_name in ['cluster4', 'cluster5', 'cluster4_5']:
        if group_name in cluster_summaries:
            _append_metric_group(lines, group_name, cluster_summaries[group_name])

    _append_metric_group(lines, f'worst_top{top_k}_main', worst_top_summary)

    lines.extend([
        '',
        '[hard-aware selection]',
        f"  selection_metric:   {selection_score.get('selection_metric', 'inter_u_composite')}",
        f"  score_select:       {selection_score['score']:.6f}",
        f"  main_overall_score: {selection_score['main_overall_score']:.6f}",
        f"  hard_cluster_score: {selection_score['hard_cluster_score']:.6f}",
        f"  hardest_k_score:    {selection_score['hardest_k_score']:.6f}",
        f"  main_count:         {int(selection_score['main_count'])}",
        f"  hard_cluster_count: {int(selection_score['hard_cluster_count'])}",
        f"  hardest_k_count:    {int(selection_score['hardest_k_count'])}",
        '',
        '[tail diagnostics]',
        f"  U Corr p5:                 {tail_diagnostics['corr_p5']:.6f}",
        f"  U R2 p5:                   {tail_diagnostics['r2_p5']:.6f}",
        f"  U RMSE p95:                {tail_diagnostics['rmse_p95']:.6f}",
        f"  U Peak Error p95:          {tail_diagnostics['peak_error_p95']:.6f}",
        f"  U/V Composite p5:          {tail_diagnostics['composite_p5']:.6f}",
        f"  Worst-{top_k} Mean U Corr: {tail_diagnostics['hardest_k_mean_corr']:.6f}",
        f"  Worst-{top_k} Mean U R2:   {tail_diagnostics['hardest_k_mean_r2']:.6f}",
        f"  Worst-{top_k} Mean Score:  {tail_diagnostics['hardest_k_mean_composite']:.6f}",
        '',
        f'[worst top-{top_k} samples]',
        'rank | test_idx | global_idx | cluster | score | u_corr | u_r2 | u_rmse | u_comp | v_corr | v_r2 | v_rmse | v_comp',
        '-' * 135,
    ])

    top_k = min(int(top_k), len(worst_order))
    for rank, idx in enumerate(worst_order[:top_k], start=1):
        lines.append(
            f"{rank:>4d} | "
            f"{int(sample_diagnostics['test_local_idx'][idx]):>8d} | "
            f"{int(sample_diagnostics['global_idx'][idx]):>10d} | "
            f"{int(sample_diagnostics['cluster_id'][idx]):>7d} | "
            f"{sample_diagnostics['composite'][idx]:>6.4f} | "
            f"{sample_diagnostics['u_corr'][idx]:>6.4f} | "
            f"{sample_diagnostics['u_r2'][idx]:>6.4f} | "
            f"{sample_diagnostics['u_rmse'][idx]:>6.4f} | "
            f"{sample_diagnostics['u_composite'][idx]:>6.4f} | "
            f"{sample_diagnostics['v_corr'][idx]:>6.4f} | "
            f"{sample_diagnostics['v_r2'][idx]:>6.4f} | "
            f"{sample_diagnostics['v_rmse'][idx]:>6.4f} | "
            f"{sample_diagnostics['v_composite'][idx]:>6.4f}"
        )

    lines.append('\n' + '=' * 80)
    return '\n'.join(lines)


def print_and_save_evaluation_report(
    *,
    save_path: str,
    group_summaries: Dict[str, Dict[str, float]],
    cluster_summaries: Dict[str, Dict[str, float]],
    worst_top_summary: Dict[str, float],
    sample_diagnostics: Dict[str, np.ndarray],
    worst_order: np.ndarray,
    tail_diagnostics: Dict[str, float],
    selection_score: Dict[str, float],
    top_k: int = 10,
) -> str:
    """Print and save the full test evaluation report."""

    text = format_evaluation_report(
        group_summaries=group_summaries,
        cluster_summaries=cluster_summaries,
        worst_top_summary=worst_top_summary,
        sample_diagnostics=sample_diagnostics,
        worst_order=worst_order,
        tail_diagnostics=tail_diagnostics,
        selection_score=selection_score,
        top_k=top_k,
    )
    print('\n' + text)
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    return text


def compute_hard_aware_selection_score(
    all_metrics: Dict[str, np.ndarray],
    global_indices: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    anomaly_global_indices: tuple[int, ...],
    hard_cluster_ids: tuple[int, ...],
    hard_k: int,
    main_weight: float,
    hard_cluster_weight: float,
    hardest_k_weight: float,
) -> Dict[str, float]:
    """Score checkpoints with main, hard-cluster, and hardest-k quality."""

    u_composite = np.asarray(all_metrics['inter_u_composite'], dtype=np.float64)
    if 'inter_v_composite' in all_metrics:
        v_composite = np.asarray(all_metrics['inter_v_composite'], dtype=np.float64)
        composite = 0.5 * (u_composite + v_composite)
        selection_metric = 'mean_u_v_composite'
    else:
        composite = u_composite
        selection_metric = 'inter_u_composite'
    global_indices = np.asarray(global_indices, dtype=np.int64)
    cluster_ids = np.asarray(cluster_ids, dtype=np.int64)

    anomaly_indices = np.asarray(anomaly_global_indices, dtype=np.int64)
    if anomaly_indices.size == 0:
        main_mask = np.ones(len(global_indices), dtype=bool)
    else:
        main_mask = ~np.isin(global_indices, anomaly_indices)

    full_score = float(np.mean(composite)) if composite.size > 0 else float('-inf')
    main_values = composite[main_mask]
    main_score = float(np.mean(main_values)) if main_values.size > 0 else full_score

    hard_cluster_mask = main_mask & np.isin(cluster_ids, np.asarray(hard_cluster_ids, dtype=np.int64))
    hard_cluster_values = composite[hard_cluster_mask]
    hard_cluster_score = (
        float(np.mean(hard_cluster_values))
        if hard_cluster_values.size > 0
        else main_score
    )

    candidate_indices = np.flatnonzero(main_mask)
    if candidate_indices.size == 0:
        candidate_indices = np.arange(composite.shape[0])
    hard_k = max(1, min(int(hard_k), int(candidate_indices.size)))
    hardest_order = candidate_indices[np.argsort(composite[candidate_indices])]
    hardest_values = composite[hardest_order[:hard_k]]
    hardest_k_score = (
        float(np.mean(hardest_values))
        if hardest_values.size > 0
        else main_score
    )

    score = (
        float(main_weight) * main_score +
        float(hard_cluster_weight) * hard_cluster_score +
        float(hardest_k_weight) * hardest_k_score
    )
    return {
        'score': float(score),
        'main_overall_score': main_score,
        'hard_cluster_score': hard_cluster_score,
        'hardest_k_score': hardest_k_score,
        'full_score': full_score,
        'main_count': int(np.sum(main_mask)),
        'hard_cluster_count': int(np.sum(hard_cluster_mask)),
        'hardest_k_count': int(hardest_values.size),
        'selection_metric': selection_metric,
    }


def format_p0_metric_summary(
    group_summaries: Dict[str, Dict[str, float]],
    selection_score: Optional[Dict[str, float]] = None,
) -> str:
    """Format the P0/main/anomaly metric summary."""

    lines = [
        '=' * 80,
        'P0 Evaluation Metrics',
        '=' * 80,
    ]
    for group_name in ['main', 'anomaly', 'full']:
        summary = group_summaries[group_name]
        lines.append(f'\n[{group_name}] n={int(summary["count"])}')
        if int(summary['count']) == 0:
            lines.append('  no samples')
            continue
        lines.append(f"  U Corr mean:      {summary['inter_u_corr_mean']:.6f}")
        lines.append(f"  U R2 mean:        {summary['inter_u_r2_mean']:.6f}")
        lines.append(f"  U RMSE mean:      {summary['inter_u_rmse_mean']:.6f}")
        lines.append(f"  U Composite mean: {summary['inter_u_composite_mean']:.6f}")
        lines.append(f"  V Corr mean:      {summary['inter_v_corr_mean']:.6f}")
        lines.append(f"  V R2 mean:        {summary['inter_v_r2_mean']:.6f}")
        lines.append(f"  V RMSE mean:      {summary['inter_v_rmse_mean']:.6f}")
        lines.append(f"  V Composite mean: {summary['inter_v_composite_mean']:.6f}")
        lines.append(f"  U/V Composite:    {summary['mean_u_v_composite_mean']:.6f}")

    if selection_score:
        lines.extend([
            '',
            '[hard-aware selection]',
            f"  selection_metric:   {selection_score.get('selection_metric', 'inter_u_composite')}",
            f"  score_select:       {selection_score['score']:.6f}",
            f"  main_overall_score: {selection_score['main_overall_score']:.6f}",
            f"  hard_cluster_score: {selection_score['hard_cluster_score']:.6f}",
            f"  hardest_k_score:    {selection_score['hardest_k_score']:.6f}",
            f"  main_count:         {int(selection_score['main_count'])}",
            f"  hard_cluster_count: {int(selection_score['hard_cluster_count'])}",
            f"  hardest_k_count:    {int(selection_score['hardest_k_count'])}",
        ])
    lines.append('\n' + '=' * 80)
    return '\n'.join(lines)


def print_and_save_p0_metric_summary(
    group_summaries: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    selection_score: Optional[Dict[str, float]] = None,
) -> str:
    """Print and optionally save the P0 metric summary."""

    text = format_p0_metric_summary(group_summaries, selection_score=selection_score)
    print('\n' + text)
    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
    return text


def save_sample_diagnostics_csv(sample_diagnostics: Dict[str, np.ndarray], save_path: str):
    """Save per-sample ranking diagnostics as CSV."""

    fieldnames = [
        'test_local_idx',
        'global_idx',
        'cluster_id',
        'composite',
        'u_corr',
        'u_r2',
        'u_rmse',
        'u_peak_error',
        'u_composite',
        'v_corr',
        'v_r2',
        'v_rmse',
        'v_peak_error',
        'v_composite',
        'min_story_corr',
        'min_story_r2',
        'story1_corr',
        'story2_corr',
        'story3_corr',
        'story1_r2',
        'story2_r2',
        'story3_r2',
    ]

    n_samples = len(sample_diagnostics['test_local_idx'])
    with open(save_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for sample_idx in range(n_samples):
            writer.writerow([
                int(sample_diagnostics['test_local_idx'][sample_idx]),
                int(sample_diagnostics['global_idx'][sample_idx]),
                int(sample_diagnostics['cluster_id'][sample_idx]),
                float(sample_diagnostics['composite'][sample_idx]),
                float(sample_diagnostics['u_corr'][sample_idx]),
                float(sample_diagnostics['u_r2'][sample_idx]),
                float(sample_diagnostics['u_rmse'][sample_idx]),
                float(sample_diagnostics['u_peak_error'][sample_idx]),
                float(sample_diagnostics['u_composite'][sample_idx]),
                float(sample_diagnostics['v_corr'][sample_idx]),
                float(sample_diagnostics['v_r2'][sample_idx]),
                float(sample_diagnostics['v_rmse'][sample_idx]),
                float(sample_diagnostics['v_peak_error'][sample_idx]),
                float(sample_diagnostics['v_composite'][sample_idx]),
                float(sample_diagnostics['min_story_corr'][sample_idx]),
                float(sample_diagnostics['min_story_r2'][sample_idx]),
                float(sample_diagnostics['story1_corr'][sample_idx]),
                float(sample_diagnostics['story2_corr'][sample_idx]),
                float(sample_diagnostics['story3_corr'][sample_idx]),
                float(sample_diagnostics['story1_r2'][sample_idx]),
                float(sample_diagnostics['story2_r2'][sample_idx]),
                float(sample_diagnostics['story3_r2'][sample_idx]),
            ])


def format_ranked_samples(
    sample_diagnostics: Dict[str, np.ndarray],
    ranked_indices: np.ndarray,
    title: str,
    top_k: int = 10,
) -> str:
    """Format a ranked sample table for terminal and text reports."""

    top_k = min(top_k, len(ranked_indices))
    lines = [title]
    lines.append('rank | test_idx | global_idx | composite | corr | r2 | rmse | peak_err | min_story_r2')
    lines.append('-' * 95)

    for rank, idx in enumerate(ranked_indices[:top_k], start=1):
        lines.append(
            f"{rank:>4d} | "
            f"{int(sample_diagnostics['test_local_idx'][idx]):>8d} | "
            f"{int(sample_diagnostics['global_idx'][idx]):>10d} | "
            f"{sample_diagnostics['composite'][idx]:>9.4f} | "
            f"{sample_diagnostics['corr'][idx]:>6.4f} | "
            f"{sample_diagnostics['r2'][idx]:>7.4f} | "
            f"{sample_diagnostics['rmse'][idx]:>6.4f} | "
            f"{sample_diagnostics['peak_error'][idx]:>8.4f} | "
            f"{sample_diagnostics['min_story_r2'][idx]:>12.4f}"
        )
    return '\n'.join(lines)


def print_and_save_sample_diagnostics(
    sample_diagnostics: Dict[str, np.ndarray],
    tail_diagnostics: Dict[str, float],
    experiment_dir: str,
    top_k: int = 10,
) -> Dict[str, np.ndarray]:
    """Print and save sample-level hard/easy case diagnostics."""

    hardest_order = np.argsort(sample_diagnostics['composite'])
    easiest_order = hardest_order[::-1]

    lines = [
        '=' * 80,
        'Sample-level Diagnostics',
        '=' * 80,
        'Note: test_local_idx is the local index within the test set; global_idx is the 0-based dataset index.',
        '',
        'Tail diagnostics:',
        f"  Corr p5:                 {tail_diagnostics['corr_p5']:.6f}",
        f"  R2 p5:                   {tail_diagnostics['r2_p5']:.6f}",
        f"  RMSE p95:                {tail_diagnostics['rmse_p95']:.6f}",
        f"  Peak Error p95:          {tail_diagnostics['peak_error_p95']:.6f}",
        f"  Composite p5:            {tail_diagnostics['composite_p5']:.6f}",
        f"  Hardest-{min(top_k, len(hardest_order))} Mean Corr:      {tail_diagnostics['hardest_k_mean_corr']:.6f}",
        f"  Hardest-{min(top_k, len(hardest_order))} Mean R2:        {tail_diagnostics['hardest_k_mean_r2']:.6f}",
        f"  Hardest-{min(top_k, len(hardest_order))} Mean Composite: {tail_diagnostics['hardest_k_mean_composite']:.6f}",
        '',
        format_ranked_samples(
            sample_diagnostics,
            hardest_order,
            title=f'Worst Top-{min(top_k, len(hardest_order))} Samples by Composite',
            top_k=top_k,
        ),
        '',
        format_ranked_samples(
            sample_diagnostics,
            easiest_order,
            title=f'Best Top-{min(top_k, len(easiest_order))} Samples by Composite',
            top_k=top_k,
        ),
        '\n' + '=' * 80,
    ]

    text = '\n'.join(lines)
    print('\n' + text)

    summary_path = os.path.join(experiment_dir, 'sample_diagnostics_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(text + '\n')

    csv_path = os.path.join(experiment_dir, 'sample_diagnostics.csv')
    save_sample_diagnostics_csv(sample_diagnostics, csv_path)

    return {
        'hardest_order': hardest_order,
        'easiest_order': easiest_order,
        'summary_path': np.array(summary_path),
        'csv_path': np.array(csv_path),
    }
