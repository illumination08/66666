import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history: Dict) -> plt.Figure:
    """Plot displacement-only loss curves, validation scores, and timing."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].semilogy(history['train_loss'], label='Train')
    axes[0, 0].semilogy(history['val_loss'], label='Val')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].legend()
    axes[0, 0].set_title('Total Loss')

    axes[0, 1].semilogy(history['loss_inter_u'], label='inter_u')
    axes[0, 1].semilogy(history['loss_freq_inter_u'], label='freq_u')
    if 'loss_velocity_consistency' in history:
        axes[0, 1].semilogy(history['loss_velocity_consistency'], label='velocity')
    if 'loss_slow_state_norm' in history:
        axes[0, 1].semilogy(history['loss_slow_state_norm'], label='slow norm')
    if 'floor_loss_mean' in history:
        axes[0, 1].semilogy(history['floor_loss_mean'], label='floor mean')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].set_title('Displacement Loss')

    axes[1, 0].plot(history['val_select_score'], label='select')
    axes[1, 0].plot(history['val_main_score'], label='main')
    axes[1, 0].plot(history['val_hard_cluster_score'], label='hard cluster')
    axes[1, 0].plot(history['val_hardest_k_score'], label='hardest k')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].legend()
    axes[1, 0].set_title('Validation Selection Score')

    axes[1, 1].plot(history['epoch_time'], label='epoch time')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Seconds')
    axes[1, 1].legend()
    axes[1, 1].set_title('Epoch Time')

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


def plot_predictions(results, sample_idx=0, time=None, ag=None):
    """Plot true and predicted displacement for one test sample."""

    u_true = results['inter_u_true'][sample_idx]
    u_pred = results['inter_u_pred'][sample_idx]
    u_corr_per_story = results['inter_u_corr_per_story'][sample_idx]

    if time is None:
        time = np.arange(u_true.shape[0])
    else:
        time = np.asarray(time).reshape(-1)

    if ag is None:
        fig, response_axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    else:
        fig = plt.figure(figsize=(12, 10))
        grid = fig.add_gridspec(4, 1, height_ratios=[0.8, 1.0, 1.0, 1.0])
        ag_axis = fig.add_subplot(grid[0, 0])
        response_axes = np.empty(3, dtype=object)
        for story_idx in range(3):
            response_axes[story_idx] = fig.add_subplot(grid[story_idx + 1, 0], sharex=ag_axis)

        ag_values = np.asarray(ag).squeeze()
        ag_axis.plot(time, ag_values, color='black', linewidth=1.0)
        ag_axis.set_ylabel('ag')
        ag_axis.set_title('Raw ground acceleration input', fontsize=10)
        ag_axis.grid(True, alpha=0.3)

    story_labels = ['1st story', '2nd story', '3rd story']
    for story_idx in range(3):
        ax = response_axes[story_idx]
        ax.plot(time, u_true[:, story_idx], 'b-', label='True', linewidth=1.2)
        ax.plot(time, u_pred[:, story_idx], 'r--', label='Predicted', linewidth=1.0)
        ax.set_ylabel(story_labels[story_idx])
        ax.set_title(f'Drift corr = {u_corr_per_story[story_idx]:.4f}', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)

    response_axes[-1].set_xlabel('Time (s)')
    plt.tight_layout()
    return fig


def plot_correlation_histogram(results):
    """Plot per-story displacement correlation histograms."""

    per_story = results['inter_u_corr_per_story']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for story_idx in range(3):
        ax = axes[story_idx]
        ax.hist(
            per_story[:, story_idx],
            bins=20,
            edgecolor='black',
            color='#4C72B0',
            alpha=0.8,
        )
        ax.set_xlabel('Correlation')
        ax.set_ylabel('Count')
        ax.set_title(f'Drift Story {story_idx + 1}\nMean: {per_story[:, story_idx].mean():.4f}')
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    return fig


def plot_metrics_overview(all_metrics: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot distribution overview for displacement evaluation metrics."""

    metric_groups = [
        ('r2', 'R2', 'higher'),
        ('corr', 'Correlation', 'higher'),
        ('rmse', 'RMSE', 'lower'),
        ('peak_error', 'Peak Error', 'lower'),
        ('composite', 'Composite Score', 'higher'),
        ('spectral_rmse', 'Spectral RMSE', 'lower'),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes_flat = axes.flatten()

    for ax_idx, (suffix, label, direction) in enumerate(metric_groups):
        ax = axes_flat[ax_idx]
        values = np.asarray(all_metrics[f'inter_u_{suffix}'])
        bp = ax.boxplot(
            [values],
            tick_labels=['Drift'],
            patch_artist=True,
            widths=0.5,
            showmeans=True,
            meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=6),
        )
        bp['boxes'][0].set_facecolor('#4C72B0')
        bp['boxes'][0].set_alpha(0.6)
        ax.text(
            1,
            np.mean(values),
            f'{np.mean(values):.4f}',
            ha='center',
            va='bottom',
            fontsize=8,
            fontweight='bold',
        )
        ax.set_title(f'{label} ({direction} better)', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Displacement Evaluation Metrics Overview', fontsize=14, fontweight='bold')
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
