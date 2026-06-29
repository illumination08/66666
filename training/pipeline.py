import os
import time

import matplotlib.pyplot as plt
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
from training.signed_features import (
    compute_signed_cumulative_features,
    standardize_per_channel,
)
from training.evaluation import (
    build_cluster_metric_groups,
    build_p0_metric_groups,
    build_sample_diagnostics,
    compute_hard_aware_selection_score,
    compute_tail_diagnostics,
    evaluate_predictions,
    print_and_save_evaluation_report,
    save_model_diagnostics_csv,
    save_model_diagnostics_summary,
    save_sample_diagnostics_csv,
    slice_metric_dict_by_indices,
    summarize_metric_group,
    summarize_model_diagnostics,
    summarize_p0_metric_groups,
)
from training.visualization import (
    plot_correlation_histogram,
    plot_gradient_history,
    plot_metrics_overview,
    plot_training_history,
    save_ranked_prediction_plots,
)
from utils.experiment import create_experiment_folder
from utils.metrics import evaluate_batch_metrics


def _resolve_validation_loss(best_val_loss: float) -> str:
    if np.isfinite(best_val_loss):
        return f'{best_val_loss:.4e}'
    return 'N/A'


def _resolve_validation_score(score: float) -> str:
    if np.isfinite(score):
        return f'{score:.6f}'
    return 'N/A'


def _get_current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]['lr'])


def _build_epoch_log(
    *,
    epoch: int,
    total_epochs: int,
    train_loss: float,
    val_loss: float,
    best_val_loss: float,
    val_select_score: float,
    best_val_select_score: float,
    avg_epoch_time: float,
    lr: float,
) -> str:
    parts = [
        f'Epoch {epoch}/{total_epochs}',
        'Mode=ms_phylstm_fast_slow_state',
        f'TrainLoss={train_loss:.4e}',
        f'ValLoss={val_loss:.4e}',
        f'Best={_resolve_validation_loss(best_val_loss)}',
        f'ValScore={_resolve_validation_score(val_select_score)}',
        f'BestScore={_resolve_validation_score(best_val_select_score)}',
        f'AvgEpochTime={avg_epoch_time:.2f}s',
        f'LR={lr:.2e}',
    ]
    return ' | '.join(parts)


def _summarize_model_parameter_stats(model: MSPhyLSTM) -> dict[str, dict[str, float]]:
    """Collect parameter statistics for the main model blocks."""

    module_specs = [
        ('event_encoder', getattr(model, 'event_encoder', None)),
        ('physics_state_proj', getattr(model, 'physics_state_proj', None)),
        ('response_lstm', getattr(model, 'response_lstm', None)),
        ('slow_state_branch', getattr(model, 'slow_state_branch', None)),
        ('response_head', getattr(model, 'response_head', None)),
    ]

    summary: dict[str, dict[str, float]] = {}
    for name, module in module_specs:
        if module is None:
            continue
        params = [param.detach().reshape(-1) for param in module.parameters()]
        if not params:
            continue
        flat = torch.cat(params)
        summary[name] = {
            'num_params': float(flat.numel()),
            'l2_norm': float(torch.linalg.vector_norm(flat).item()),
            'mean_abs': float(flat.abs().mean().item()),
            'max_abs': float(flat.abs().max().item()),
        }
    return summary


def _save_parameter_diagnostics(summary: dict[str, dict[str, float]], save_path: str) -> None:
    """Persist parameter statistics as a plain-text report."""

    if not summary:
        return

    lines = ['MSPhyLSTM Parameter Diagnostics', '=' * 60]
    for module_name, stats in summary.items():
        lines.append(module_name)
        lines.append(f"  num_params: {int(stats['num_params'])}")
        lines.append(f"  l2_norm: {stats['l2_norm']:.6f}")
        lines.append(f"  mean_abs: {stats['mean_abs']:.6f}")
        lines.append(f"  max_abs: {stats['max_abs']:.6f}")
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def _build_dataloader_kwargs() -> dict:
    """Build shared DataLoader kwargs."""

    return {'pin_memory': torch.cuda.is_available()}


def _build_train_sample_weights(
    *,
    global_indices: np.ndarray,
    cluster_ids_all: np.ndarray,
    hp: HyperParameters,
) -> np.ndarray:
    """Assign larger sample weights to hard clusters during loss computation."""

    weights = np.ones(len(global_indices), dtype=np.float32)
    hard_mask = np.isin(cluster_ids_all[global_indices], np.asarray(hp.hard_cluster_ids, dtype=np.int64))
    anomaly_mask = np.isin(global_indices, np.asarray(hp.anomaly_global_indices, dtype=np.int64))
    weights[hard_mask & ~anomaly_mask] = float(hp.hard_cluster_loss_weight)
    return weights


def _evaluate_selection_score(
    *,
    model: MSPhyLSTM,
    data_loader: DataLoader,
    device: str,
    dt: float,
    global_indices: np.ndarray,
    cluster_ids: np.ndarray,
    hp: HyperParameters,
) -> dict[str, float]:
    """Evaluate the hard-aware validation selection score on one loader."""

    results = evaluate_predictions(
        model,
        data_loader,
        device,
        target_scale=None,
        diagnostics_enabled=False,
    )
    metrics = evaluate_batch_metrics(results, dt=dt)
    return compute_hard_aware_selection_score(
        metrics,
        global_indices,
        cluster_ids,
        anomaly_global_indices=hp.anomaly_global_indices,
        hard_cluster_ids=hp.hard_cluster_ids,
        hard_k=hp.hardest_k,
        main_weight=hp.select_main_weight,
        hard_cluster_weight=hp.select_hard_cluster_weight,
        hardest_k_weight=hp.select_hardest_k_weight,
    )


def main():
    """Run one full training, selection, evaluation, and export pipeline."""

    hp = HyperParameters()
    experiment_dir = create_experiment_folder()

    torch.set_default_dtype(torch.float32)
    torch.manual_seed(hp.random_seed)
    np.random.seed(hp.random_seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = resolve_device()
    print(f'Using device: {device}')
    print(f'Default torch dtype: {torch.get_default_dtype()}')
    print(f'TF32 enabled: {torch.cuda.is_available() and torch.backends.cuda.matmul.allow_tf32}')
    print(f'MPS available: {hasattr(torch.backends, "mps") and torch.backends.mps.is_available()}')

    data = load_mrf_data(hp.data_path)
    print(
        f"Loaded: X={data['X'].shape}, Y={data['Y'].shape} | "
        f"train={len(data['train_idx'])}, val={len(data['val_idx'])}, test={len(data['test_idx'])}"
    )

    X_raw = data['X']
    Y = data['Y']
    physics_state = data.get('physics_state')
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    test_idx = data['test_idx']
    X = X_raw

    if hp.use_physics_state_features:
        if physics_state is None:
            raise ValueError('use_physics_state_features=True, but physics_state_tf is missing from data_path.')
        if physics_state.shape[:2] != X_raw.shape:
            raise ValueError(
                f'physics_state_tf shape {physics_state.shape} does not match input_tf shape {X_raw.shape}.'
            )
        raw_dim = getattr(hp, 'physics_state_raw_dim', hp.physics_state_dim)
        if physics_state.shape[-1] != raw_dim:
            raise ValueError(
                f'physics_state_tf last dim {physics_state.shape[-1]} != '
                f'physics_state_raw_dim {raw_dim}.'
            )
        print(f'Physics state features enabled: {physics_state.shape}')
    else:
        physics_state = None

    cluster_ids_all = load_cluster_assignments(hp.cluster_assignment_path, n_samples=X_raw.shape[0])
    val_cluster_ids = cluster_ids_all[val_idx]
    test_cluster_ids = cluster_ids_all[test_idx]
    print(f'Cluster assignments loaded: {hp.cluster_assignment_path}')

    if hp.use_input_normalization:
        normalizer = build_input_normalizer(
            X_train=X_raw[train_idx],
            percentile=hp.normalization_percentile,
        )
        X = apply_input_normalization(X_raw, normalizer)
        print('\nInput normalization enabled:')
        print(f"  input |ag| p{hp.normalization_percentile:.0f}: {normalizer['input_scale']:.6f}")
        print('  target inter_u: no normalization')
    else:
        normalizer = {
            'input_scale': np.float64(1.0),
            'target_scale': np.ones(hp.n_dof, dtype=np.float64),
            'percentile': 100.0,
        }

    if physics_state is not None and getattr(hp, 'use_signed_features', False):
        signed_feats = compute_signed_cumulative_features(
            ag=X[..., 0] if X.ndim == 3 else X,
            dt=hp.dt,
            feature_types=hp.signed_feature_types,
        )
        signed_feats = standardize_per_channel(signed_feats, train_idx)
        physics_state = np.concatenate(
            [physics_state.astype(np.float32), signed_feats], axis=-1
        )
        print(
            f'Signed cumulative features appended: +{signed_feats.shape[-1]} channels '
            f'({list(hp.signed_feature_types)}) -> physics_state {physics_state.shape}'
        )
        if physics_state.shape[-1] != hp.physics_state_dim:
            raise ValueError(
                f'assembled physics_state last dim {physics_state.shape[-1]} '
                f'!= physics_state_dim {hp.physics_state_dim}.'
            )

    train_sample_weights = _build_train_sample_weights(
        global_indices=train_idx,
        cluster_ids_all=cluster_ids_all,
        hp=hp,
    )
    print(
        f'Hard-cluster train weighting: clusters={hp.hard_cluster_ids}, '
        f'weight={hp.hard_cluster_loss_weight:.2f}, '
        f'weighted_samples={int(np.sum(train_sample_weights > 1.0))}'
    )

    train_dataset = MRFDataset(
        X[train_idx],
        Y[train_idx],
        sample_weight=train_sample_weights,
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

    loader_kwargs = _build_dataloader_kwargs()
    train_loader = DataLoader(
        train_dataset,
        batch_size=hp.train_batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=hp.val_batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=hp.test_batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    model = MSPhyLSTM(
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
        use_residual_head=getattr(hp, 'use_residual_head', False),
        residual_head_hidden=getattr(hp, 'residual_head_hidden', 64),
        residual_energy_index=getattr(hp, 'residual_energy_index', 6),
        residual_gate_threshold=getattr(hp, 'residual_gate_threshold', 0.85),
        dropout=hp.model_dropout,
        activation=hp.model_activation,
    ).to(device)

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f'Model parameters: {total_params:,} (trainable: {trainable_params:,})')

    loss_fn = DisplacementLoss(
        lambda_inter_u=hp.loss_inter_u_weight,
        use_freq_loss=hp.enable_freq_loss,
        lambda_freq_inter_u=hp.loss_freq_inter_u_weight,
        freq_loss_type=hp.freq_loss_type,
        freq_spectrum_type=hp.freq_spectrum_type,
        lambda_slow_state_norm=hp.loss_slow_state_norm_weight,
        lambda_tail_dc=getattr(hp, 'loss_tail_dc_weight', 0.0),
        tail_dc_fraction=getattr(hp, 'tail_dc_fraction', 0.25),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=hp.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=hp.scheduler_factor,
        patience=hp.scheduler_patience,
    )
    total_epochs = hp.num_epochs

    trainer = MSPhyLSTMTrainer(
        model=model,
        loss_fn=loss_fn,
        device=device,
    )
    history = {
        'train_loss': [],
        'val_loss': [],
        'loss_inter_u': [],
        'loss_freq_inter_u': [],
        'loss_slow_state_norm': [],
        'loss_tail_dc': [],
        'floor_loss_mean': [],
        'epoch_time': [],
        'val_select_score': [],
        'val_main_score': [],
        'val_hard_cluster_score': [],
        'val_hardest_k_score': [],
    }
    for key in trainer.grad_module_map:
        history[key] = []

    best_val_loss = float('inf')
    best_val_select_score = float('-inf')
    best_val_selection_score_parts = {}
    best_model_path = os.path.join(experiment_dir, 'best_model.pth')
    epoch_durations = []

    print(f'\nStarting training ({total_epochs} total epochs)...')
    for epoch in range(total_epochs):
        sync_device_if_needed(device)
        epoch_start = time.perf_counter()

        train_losses = trainer.train_epoch(
            train_loader,
            optimizer,
            epoch=epoch,
        )
        val_losses = trainer.validate(val_loader, epoch=epoch)
        val_selection_score = _evaluate_selection_score(
            model=model,
            data_loader=val_loader,
            device=device,
            dt=data['dt'],
            global_indices=val_idx,
            cluster_ids=val_cluster_ids,
            hp=hp,
        )
        scheduler.step(val_losses['total_loss'])

        history['train_loss'].append(train_losses['total_loss'])
        history['val_loss'].append(val_losses['total_loss'])
        history['loss_inter_u'].append(train_losses['loss_inter_u'])
        history['loss_freq_inter_u'].append(train_losses.get('loss_freq_inter_u', 0.0))
        history['loss_slow_state_norm'].append(train_losses.get('loss_slow_state_norm', 0.0))
        history['loss_tail_dc'].append(train_losses.get('loss_tail_dc', 0.0))
        history['floor_loss_mean'].append(train_losses.get('floor_loss_mean', 0.0))
        history['val_select_score'].append(val_selection_score['score'])
        history['val_main_score'].append(val_selection_score['main_overall_score'])
        history['val_hard_cluster_score'].append(val_selection_score['hard_cluster_score'])
        history['val_hardest_k_score'].append(val_selection_score['hardest_k_score'])
        for key in trainer.grad_module_map:
            history[key].append(train_losses.get(key, 0.0))

        if val_losses['total_loss'] < best_val_loss:
            best_val_loss = val_losses['total_loss']
        if val_selection_score['score'] > best_val_select_score:
            best_val_select_score = val_selection_score['score']
            best_val_selection_score_parts = val_selection_score.copy()
            torch.save(model.state_dict(), best_model_path)

        sync_device_if_needed(device)
        epoch_duration = time.perf_counter() - epoch_start
        epoch_durations.append(epoch_duration)
        history['epoch_time'].append(epoch_duration)

        should_log = ((epoch + 1) % hp.log_interval_epochs == 0) or (epoch + 1 == total_epochs)
        if should_log:
            avg_epoch_time = float(np.mean(epoch_durations))
            current_lr = _get_current_lr(optimizer)
            print(_build_epoch_log(
                epoch=epoch + 1,
                total_epochs=total_epochs,
                train_loss=train_losses['total_loss'],
                val_loss=val_losses['total_loss'],
                best_val_loss=best_val_loss,
                val_select_score=val_selection_score['score'],
                best_val_select_score=best_val_select_score,
                avg_epoch_time=avg_epoch_time,
                lr=current_lr,
            ))

    print('\nTraining completed!')
    selected_checkpoint_path = None
    selected_checkpoint_tag = 'latest'
    if os.path.exists(best_model_path) and np.isfinite(best_val_select_score):
        selected_checkpoint_path = best_model_path
        selected_checkpoint_tag = 'best_hard_aware_model'

    if selected_checkpoint_path is not None:
        model.load_state_dict(torch.load(selected_checkpoint_path, map_location=device))
    else:
        torch.save(model.state_dict(), best_model_path)
        selected_checkpoint_path = best_model_path
        selected_checkpoint_tag = 'latest_saved_model'

    print(f'Using checkpoint for evaluation: {selected_checkpoint_tag}')

    print('\nEvaluating on test set...')
    results = evaluate_predictions(
        model,
        test_loader,
        device,
        target_scale=None,
        diagnostics_enabled=hp.enable_model_diagnostics,
    )
    results['test_local_indices'] = np.arange(len(test_idx), dtype=np.int64)
    results['test_global_indices'] = test_idx.copy()

    all_metrics = evaluate_batch_metrics(results, dt=data['dt'])
    p0_metric_groups = build_p0_metric_groups(
        all_metrics,
        test_idx,
        hp.anomaly_global_indices,
    )
    p0_metric_summaries = summarize_p0_metric_groups(p0_metric_groups)
    cluster_metric_groups = build_cluster_metric_groups(
        all_metrics,
        test_idx,
        test_cluster_ids,
        hp.hard_cluster_ids,
        exclude_global_indices=hp.anomaly_global_indices,
    )
    cluster_metric_summaries = summarize_p0_metric_groups(cluster_metric_groups)
    test_selection_score = compute_hard_aware_selection_score(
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
    results['full_metrics'] = p0_metric_groups['full']
    results['main_metrics'] = p0_metric_groups['main']
    results['anomaly_metrics'] = p0_metric_groups['anomaly']
    results['p0_metric_summaries'] = p0_metric_summaries
    results['test_selection_score'] = test_selection_score

    sample_diagnostics = build_sample_diagnostics(results, all_metrics, test_idx, cluster_ids=test_cluster_ids)
    main_sample_mask = ~np.isin(test_idx, np.asarray(hp.anomaly_global_indices, dtype=np.int64))
    tail_diagnostics = compute_tail_diagnostics(
        sample_diagnostics,
        hard_k=hp.hardest_k,
        candidate_mask=main_sample_mask,
    )
    hardest_order = tail_diagnostics['hardest_order']
    easiest_order = np.argsort(sample_diagnostics['composite'])[::-1]
    worst_top_indices = hardest_order[:hp.hardest_k]
    worst_top_metric_summary = summarize_metric_group(
        slice_metric_dict_by_indices(all_metrics, worst_top_indices)
    )
    save_sample_diagnostics_csv(
        sample_diagnostics,
        os.path.join(experiment_dir, 'sample_diagnostics.csv'),
    )
    print_and_save_evaluation_report(
        save_path=os.path.join(experiment_dir, 'evaluation_summary.txt'),
        group_summaries=p0_metric_summaries,
        cluster_summaries=cluster_metric_summaries,
        worst_top_summary=worst_top_metric_summary,
        sample_diagnostics=sample_diagnostics,
        worst_order=hardest_order,
        tail_diagnostics=tail_diagnostics,
        selection_score=test_selection_score,
        top_k=hp.hardest_k,
    )
    results['sample_diagnostics'] = sample_diagnostics
    results['tail_diagnostics'] = tail_diagnostics
    results['hardest_order'] = hardest_order
    results['easiest_order'] = easiest_order

    model_diagnostics_summary = summarize_model_diagnostics(results)
    results['model_diagnostics_summary'] = model_diagnostics_summary
    save_model_diagnostics_summary(
        model_diagnostics_summary,
        os.path.join(experiment_dir, 'model_diagnostics_summary.txt'),
    )
    parameter_diagnostics = _summarize_model_parameter_stats(model)
    _save_parameter_diagnostics(
        parameter_diagnostics,
        os.path.join(experiment_dir, 'parameter_diagnostics.txt'),
    )
    if hp.enable_model_diagnostics:
        save_model_diagnostics_csv(
            results,
            test_idx,
            os.path.join(experiment_dir, 'model_diagnostics_per_sample.csv'),
        )

    print('\nTest Results:')
    print(f"  Inter-story Drift correlation: {np.mean(results['inter_u_correlations']):.4f}")
    print(f"  Inter-story Drift R2: {np.mean(all_metrics['inter_u_r2']):.4f} (min: {np.min(all_metrics['inter_u_r2']):.4f})")
    print(f"  Inter-story Drift RMSE: {np.mean(all_metrics['inter_u_rmse']):.4f}")
    print(f"  Inter-story Drift Composite: {np.mean(all_metrics['inter_u_composite']):.4f}")

    additional_info = {
        'model_mode': 'ms_phylstm_fast_slow_state',
        'use_slow_state_branch': hp.use_slow_state_branch,
        'slow_state_dim': hp.slow_state_dim,
        'use_physics_state_in_fast': hp.use_physics_state_in_fast,
        'loss_slow_state_norm_weight': hp.loss_slow_state_norm_weight,
        'hard_cluster_loss_weight': hp.hard_cluster_loss_weight,
        'target_normalization': 'inter_u none',
        'trainable_parameters': trainable_params,
        'final_train_loss': history['train_loss'][-1],
        'final_slow_state_norm_loss': history['loss_slow_state_norm'][-1],
        'best_val_loss': best_val_loss,
        'best_val_select_score': best_val_select_score,
        'best_val_main_overall_score': best_val_selection_score_parts.get('main_overall_score', 'N/A'),
        'best_val_hard_cluster_score': best_val_selection_score_parts.get('hard_cluster_score', 'N/A'),
        'best_val_hardest_k_score': best_val_selection_score_parts.get('hardest_k_score', 'N/A'),
        'selected_checkpoint': selected_checkpoint_tag,
        'selected_checkpoint_path': selected_checkpoint_path if selected_checkpoint_path is not None else 'N/A',
        'avg_epoch_time_s': float(np.mean(epoch_durations)),
        'mean_u_corr': np.mean(results['inter_u_correlations']),
        'mean_u_r2': np.mean(all_metrics['inter_u_r2']),
        'mean_u_rmse': np.mean(all_metrics['inter_u_rmse']),
        'mean_u_composite': np.mean(all_metrics['inter_u_composite']),
        'main_mean_composite': p0_metric_summaries['main']['inter_u_composite_mean'],
        'anomaly_mean_composite': p0_metric_summaries['anomaly']['inter_u_composite_mean'],
        'full_mean_composite': p0_metric_summaries['full']['inter_u_composite_mean'],
        'test_score_select': test_selection_score['score'],
        'test_selection_metric': test_selection_score.get('selection_metric', 'N/A'),
        'corr_p5': tail_diagnostics['corr_p5'],
        'r2_p5': tail_diagnostics['r2_p5'],
        'rmse_p95': tail_diagnostics['rmse_p95'],
        'composite_p5': tail_diagnostics['composite_p5'],
        'hardest10_mean_r2': tail_diagnostics['hardest_k_mean_r2'],
        'hardest10_mean_composite': tail_diagnostics['hardest_k_mean_composite'],
        'num_parameters': total_params,
    }
    additional_info[f'input_abs_p{hp.normalization_percentile:.0f}_scale'] = float(normalizer['input_scale'])
    if model_diagnostics_summary:
        additional_info.update(model_diagnostics_summary)
    if parameter_diagnostics:
        additional_info['response_lstm_param_l2'] = parameter_diagnostics.get('response_lstm', {}).get('l2_norm', 'N/A')
        additional_info['slow_state_branch_param_l2'] = parameter_diagnostics.get('slow_state_branch', {}).get('l2_norm', 'N/A')
        additional_info['response_head_param_l2'] = parameter_diagnostics.get('response_head', {}).get('l2_norm', 'N/A')
    hp.save_to_txt(os.path.join(experiment_dir, 'hyperparameters.txt'), additional_info)

    fig1 = plot_training_history(history)
    fig1.savefig(os.path.join(experiment_dir, 'training_history.png'), dpi=150)
    plt.close(fig1)

    fig2 = plot_gradient_history(history)
    fig2.savefig(os.path.join(experiment_dir, 'gradient_history.png'), dpi=150)
    plt.close(fig2)

    fig3 = plot_correlation_histogram(results)
    fig3.savefig(os.path.join(experiment_dir, 'correlation_histogram.png'), dpi=150)
    plt.close(fig3)

    fig4 = plot_metrics_overview(all_metrics)
    fig4.savefig(os.path.join(experiment_dir, 'metrics_overview.png'), dpi=150)
    plt.close(fig4)

    saved_prediction_plots = save_ranked_prediction_plots(
        results=results,
        composite_scores=sample_diagnostics['composite'],
        time_axis=data['time'],
        global_indices=test_idx,
        experiment_dir=experiment_dir,
        best_top_k=3,
        worst_top_k=10,
        raw_ag=X_raw[test_idx],
        ranking_indices=hardest_order,
    )

    print(f'\nOutputs saved to: {experiment_dir}')
    print('  Files:')
    print('    - metrics_overview.png')
    print('    - evaluation_summary.txt')
    print('    - gradient_history.png')
    print('    - sample_diagnostics.csv')
    if hp.enable_model_diagnostics:
        print('    - model_diagnostics_summary.txt')
        print('    - model_diagnostics_per_sample.csv')
    print('    - parameter_diagnostics.txt')
    print(f"    - best top3 prediction plots: {len(saved_prediction_plots['best'])}")
    print(f"    - worst top10 prediction plots: {len(saved_prediction_plots['worst'])}")

    return model, history, results, hp


if __name__ == '__main__':
    model, history, results, hp = main()
