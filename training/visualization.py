import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np


def _trapezoidal_integrate(values: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Integrate values with the trapezoidal rule for plotting."""

    if values.shape[0] < 2:
        return np.zeros_like(values)

    dt = float(np.mean(np.diff(time)))
    integrated = np.zeros_like(values)
    increments = 0.5 * (values[:-1] + values[1:]) * dt
    integrated[1:] = np.cumsum(increments, axis=0)
    return integrated


def _demean_simpson_integrate(values: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Demean velocity and integrate with Simpson-style increments for plotting."""

    if values.shape[0] < 2:
        return np.zeros_like(values)

    values = values - np.mean(values, axis=0, keepdims=True)
    dt = float(np.mean(np.diff(time)))
    integrated = np.zeros_like(values)
    integrated[1] = 0.5 * (values[0] + values[1]) * dt
    for idx in range(2, values.shape[0]):
        integrated[idx] = integrated[idx - 2] + (values[idx - 2] + 4.0 * values[idx - 1] + values[idx]) * (dt / 3.0)
    return integrated


def _integrate_velocity_for_plot(values: np.ndarray, time: np.ndarray, integration_method: str) -> tuple[np.ndarray, str]:
    """Return the plotted velocity integration trace and legend label."""

    if integration_method == 'trapezoidal':
        return _trapezoidal_integrate(values, time), 'Integrated v'
    if integration_method == 'demean_simpson':
        return _demean_simpson_integrate(values, time), 'Integrated v'
    raise ValueError(f'Unsupported integration_method: {integration_method}')


def plot_training_history(history: Dict) -> plt.Figure:
    """Plot loss curves, validation scores, and FAMO or timing trends."""

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    axes[0, 0].semilogy(history['train_loss'], label='Train')
    axes[0, 0].semilogy(history['val_loss'], label='Val')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].legend()
    axes[0, 0].set_title('Total Loss')

    axes[0, 1].semilogy(history['loss_inter_u'], label='inter_u')
    if 'loss_inter_u_base' in history:
        axes[0, 1].semilogy(history['loss_inter_u_base'], label='inter_u_base')
    axes[0, 1].semilogy(history['loss_inter_v'], label='inter_v')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Data Loss')
    axes[0, 1].legend()
    axes[0, 1].set_title('Data Loss')

    axes[0, 2].semilogy(history['loss_u_to_v_consistency'], label='du/dt vs v')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Consistency Loss')
    axes[0, 2].legend()
    axes[0, 2].set_title('Displacement-Velocity Consistency')

    axes[1, 0].semilogy(history['loss_freq_inter_u'], label='freq_u')
    axes[1, 0].semilogy(history['loss_freq_inter_v'], label='freq_v')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Frequency Loss')
    axes[1, 0].legend()
    axes[1, 0].set_title('Frequency Domain Loss')

    axes[1, 1].plot(history['val_select_score'], label='select')
    axes[1, 1].plot(history['val_main_score'], label='main')
    axes[1, 1].plot(history['val_hard_cluster_score'], label='hard cluster')
    axes[1, 1].plot(history['val_hardest_k_score'], label='hardest k')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].set_title('Validation Selection Score')

    if history.get('famo_w_u') and any(value > 0 for value in history['famo_w_u']):
        axes[1, 2].plot(history['famo_w_u'], label='u total')
        axes[1, 2].plot(history['famo_w_v'], label='v total')
        axes[1, 2].plot(history['famo_w_consistency'], label='u_to_v')
        axes[1, 2].set_ylabel('Weight')
        axes[1, 2].set_title('FAMO Weights')
    else:
        axes[1, 2].plot(history['epoch_time'], label='epoch time')
        axes[1, 2].set_ylabel('Seconds')
        axes[1, 2].set_title('Epoch Time')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].legend()

    plt.tight_layout()
    return fig


def plot_gradient_history(history: Dict) -> plt.Figure:
    """Plot tracked module gradient norms across epochs."""

    grad_keys = [key for key in history.keys() if key.startswith('grad_')]
    if not grad_keys:
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        ax.text(0.5, 0.5, 'No gradient diagnostics', ha='center', va='center', fontsize=12)
        ax.axis('off')
        return fig

    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    for key in grad_keys:
        ax.semilogy(history[key], label=key.replace('grad_', ''))

    ax.legend(loc='upper right', fontsize=8, ncol=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Gradient L2 Norm')
    ax.set_title('Gradient Diagnostics')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_predictions(results, sample_idx=0, time=None, ag=None, integration_method='demean_simpson'):
    """Plot true/predicted displacement and velocity for one test sample."""

    u_true = results['inter_u_true'][sample_idx]
    u_pred = results['inter_u_pred'][sample_idx]
    v_true = results['inter_v_true'][sample_idx]
    v_pred = results['inter_v_pred'][sample_idx]
    u_corr_per_story = results['inter_u_corr_per_story'][sample_idx]
    v_corr_per_story = results['inter_v_corr_per_story'][sample_idx]

    if time is None:
        time = np.arange(u_true.shape[0])
    else:
        time = np.asarray(time).reshape(-1)

    u_integrated, integrated_label = _integrate_velocity_for_plot(v_pred, time, integration_method)

    if ag is None:
        fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
        ag_axis = None
        response_axes = axes
    else:
        fig = plt.figure(figsize=(14, 12))
        grid = fig.add_gridspec(4, 2, height_ratios=[0.8, 1.0, 1.0, 1.0])
        ag_axis = fig.add_subplot(grid[0, :])
        response_axes = np.empty((3, 2), dtype=object)
        for story_idx in range(3):
            response_axes[story_idx, 0] = fig.add_subplot(grid[story_idx + 1, 0], sharex=ag_axis)
            response_axes[story_idx, 1] = fig.add_subplot(grid[story_idx + 1, 1], sharex=ag_axis)

        ag_values = np.asarray(ag).squeeze()
        ag_axis.plot(time, ag_values, color='black', linewidth=1.0)
        ag_axis.set_ylabel('ag')
        ag_axis.set_title('Raw ground acceleration input', fontsize=10)
        ag_axis.grid(True, alpha=0.3)

    story_labels = ['1st story', '2nd story', '3rd story']

    for story_idx in range(3):
        response_axes[story_idx, 0].plot(time, u_true[:, story_idx], 'b-', label='True', linewidth=1.2)
        response_axes[story_idx, 0].plot(time, u_pred[:, story_idx], 'r--', label='Predicted', linewidth=1.0)
        response_axes[story_idx, 0].plot(
            time,
            u_integrated[:, story_idx],
            color='#ff7f0e',
            linestyle=':',
            label=integrated_label,
            linewidth=1.0,
        )
        response_axes[story_idx, 0].set_ylabel(story_labels[story_idx])
        response_axes[story_idx, 0].set_title(f'Drift corr = {u_corr_per_story[story_idx]:.4f}', fontsize=10)
        response_axes[story_idx, 0].grid(True, alpha=0.3)
        response_axes[story_idx, 0].legend(loc='upper right', fontsize=8)

        response_axes[story_idx, 1].plot(time, v_true[:, story_idx], 'b-', label='True', linewidth=1.2)
        response_axes[story_idx, 1].plot(time, v_pred[:, story_idx], 'r--', label='Predicted', linewidth=1.0)
        response_axes[story_idx, 1].set_title(f'Velocity corr = {v_corr_per_story[story_idx]:.4f}', fontsize=10)
        response_axes[story_idx, 1].grid(True, alpha=0.3)
        response_axes[story_idx, 1].legend(loc='upper right', fontsize=8)

    response_axes[-1, 0].set_xlabel('Time (s)')
    response_axes[-1, 1].set_xlabel('Time (s)')
    plt.tight_layout()
    return fig


def plot_correlation_histogram(results):
    """Plot per-story correlation histograms for displacement and velocity."""

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row_idx, (key, title) in enumerate([
        ('inter_u_corr_per_story', 'Drift'),
        ('inter_v_corr_per_story', 'Velocity'),
    ]):
        per_story = results[key]
        for story_idx in range(3):
            ax = axes[row_idx, story_idx]
            ax.hist(
                per_story[:, story_idx],
                bins=20,
                edgecolor='black',
                color='#4C72B0',
                alpha=0.8,
            )
            ax.set_xlabel('Correlation')
            ax.set_ylabel('Count')
            ax.set_title(f'{title} Story {story_idx + 1}\nMean: {per_story[:, story_idx].mean():.4f}')
            ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    return fig


def plot_metrics_overview(all_metrics: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot distribution overview for the main evaluation metrics."""

    metric_groups = [
        ('r2', 'R2', 'higher'),
        ('corr', 'Correlation', 'higher'),
        ('rmse', 'RMSE', 'lower'),
        ('peak_error', 'Peak Error', 'lower'),
        ('composite', 'Composite Score', 'higher'),
        ('spectral_rmse', 'Spectral RMSE', 'lower'),
    ]
    var_names = ['inter_u', 'inter_v']
    var_labels = ['Drift', 'Velocity']
    var_colors = ['#4C72B0', '#55A868']

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes_flat = axes.flatten()

    for ax_idx, (suffix, label, direction) in enumerate(metric_groups):
        ax = axes_flat[ax_idx]
        data_to_plot = []
        labels_to_plot = []
        colors_to_plot = []
        for var_name, var_label, var_color in zip(var_names, var_labels, var_colors):
            key = f'{var_name}_{suffix}'
            if key in all_metrics:
                data_to_plot.append(all_metrics[key])
                labels_to_plot.append(var_label)
                colors_to_plot.append(var_color)

        bp = ax.boxplot(
            data_to_plot,
            tick_labels=labels_to_plot,
            patch_artist=True,
            widths=0.5,
            showmeans=True,
            meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=6),
        )
        for patch, color in zip(bp['boxes'], colors_to_plot):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        for box_idx, values in enumerate(data_to_plot):
            if len(values) > 0:
                ax.text(
                    box_idx + 1,
                    np.mean(values),
                    f'{np.mean(values):.4f}',
                    ha='center',
                    va='bottom',
                    fontsize=8,
                    fontweight='bold',
                )

        ax.set_title(f'{label} ({direction} better)', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Comprehensive Evaluation Metrics Overview', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def save_ranked_prediction_plots(
    *,
    results: Dict,
    composite_scores: np.ndarray,
    time_axis: np.ndarray,
    global_indices: np.ndarray,
    experiment_dir: str,
    best_top_k: int = 3,
    worst_top_k: int = 10,
    raw_ag: Optional[np.ndarray] = None,
    ranking_indices: Optional[np.ndarray] = None,
    integration_method: str = 'demean_simpson',
) -> Dict[str, list[str]]:
    """Save prediction plots for the best and worst ranked samples."""

    save_records = {'best': [], 'worst': []}
    worst_order = np.argsort(composite_scores) if ranking_indices is None else np.asarray(ranking_indices, dtype=np.int64)
    ranked_specs = {
        'best': (np.argsort(composite_scores)[::-1], int(best_top_k), True),
        'worst': (worst_order, int(worst_top_k), True),
    }

    for label, (ranked_indices, top_k, include_ag) in ranked_specs.items():
        for rank, sample_idx in enumerate(ranked_indices[:top_k], start=1):
            global_idx = int(global_indices[sample_idx])
            ag = raw_ag[sample_idx] if include_ag and raw_ag is not None else None
            fig = plot_predictions(
                results,
                sample_idx=sample_idx,
                time=time_axis,
                ag=ag,
                integration_method=integration_method,
            )
            fig.suptitle(
                f'{label.title()} Top-{rank} Prediction - TestIdx {sample_idx} / GlobalIdx {global_idx} '
                f'(composite = {composite_scores[sample_idx]:.4f})',
                fontsize=14,
                fontweight='bold',
            )
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            save_path = os.path.join(
                experiment_dir,
                f'prediction_{label}_top{rank}_testidx_{sample_idx}_globalidx_{global_idx}.png',
            )
            fig.savefig(save_path, dpi=150)
            plt.close(fig)
            save_records[label].append(save_path)

    return save_records
