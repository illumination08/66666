import sys
from typing import Dict, Optional

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""

    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""

    return np.mean(np.abs(y_true - y_pred))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination with a constant-signal fallback."""

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-10:
        return 1.0
    return 1.0 - ss_res / ss_tot


def correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation over flattened arrays."""

    corr_matrix = np.corrcoef(y_true.flatten(), y_pred.flatten())
    return corr_matrix[0, 1]


def peak_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Relative error between absolute peak amplitudes."""

    true_peak = np.max(np.abs(y_true))
    pred_peak = np.max(np.abs(y_pred))
    if true_peak < 1e-10:
        return 0.0
    return abs(true_peak - pred_peak) / true_peak


def spectral_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE between normalized one-sided FFT magnitudes."""

    fft_true = np.abs(np.fft.rfft(y_true))
    fft_pred = np.abs(np.fft.rfft(y_pred))
    n = len(y_true)
    fft_true = fft_true / n
    fft_pred = fft_pred / n
    return np.sqrt(np.mean((fft_true - fft_pred) ** 2))


def composite_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Bounded aggregate score combining shape, scale, and peak quality."""

    if weights is None:
        weights = {
            'r2': 0.30,
            'corr': 0.30,
            'rmse': 0.30,
            'peak': 0.10,
        }

    r2_val = max(0, r_squared(y_true, y_pred))
    corr_val = max(0, correlation(y_true, y_pred))
    rmse_val = rmse(y_true, y_pred)
    peak_val = peak_error(y_true, y_pred)

    score = (
        weights.get('r2', 0.30) * r2_val +
        weights.get('corr', 0.30) * corr_val +
        weights.get('rmse', 0.30) * max(0, 1.0 - rmse_val) +
        weights.get('peak', 0.10) * max(0, 1.0 - peak_val)
    )
    return float(np.clip(score, 0, 1))


def evaluate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dt: float = 0.02,
    variable_name: str = '',
) -> Dict[str, float]:
    """Evaluate all scalar metrics for one variable."""

    del dt
    yt = y_true.flatten()
    yp = y_pred.flatten()
    prefix = f'{variable_name}_' if variable_name else ''
    return {
        f'{prefix}rmse': rmse(yt, yp),
        f'{prefix}mae': mae(yt, yp),
        f'{prefix}r2': r_squared(yt, yp),
        f'{prefix}corr': correlation(yt, yp),
        f'{prefix}peak_error': peak_error(yt, yp),
        f'{prefix}spectral_rmse': spectral_rmse(yt, yp),
        f'{prefix}composite': composite_score(yt, yp),
    }


def _evaluate_variable_batch(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, np.ndarray]:
    """Evaluate metrics per sample and per story for one variable."""

    n_samples, _, n_story = y_true.shape
    metric_funcs = {
        'rmse': rmse,
        'mae': mae,
        'r2': r_squared,
        'corr': correlation,
        'peak_error': peak_error,
        'spectral_rmse': spectral_rmse,
        'composite': composite_score,
    }
    all_metrics = {}
    per_story_acc = {name: np.zeros((n_samples, n_story)) for name in metric_funcs}

    for s in range(n_story):
        for i in range(n_samples):
            yt = y_true[i, :, s]
            yp = y_pred[i, :, s]
            for name, func in metric_funcs.items():
                per_story_acc[name][i, s] = func(yt, yp)

    for name in metric_funcs:
        all_metrics[f'{prefix}_{name}'] = per_story_acc[name].mean(axis=1)
        all_metrics[f'{prefix}_{name}_per_story'] = per_story_acc[name]
    return all_metrics


def evaluate_batch_metrics(results, dt=0.01):
    """Evaluate displacement and optional velocity metrics from prediction results."""

    del dt
    all_metrics = {}
    all_metrics.update(_evaluate_variable_batch(
        results['inter_u_true'],
        results['inter_u_pred'],
        'inter_u',
    ))
    if 'inter_v_true' in results and 'inter_v_pred' in results:
        all_metrics.update(_evaluate_variable_batch(
            results['inter_v_true'],
            results['inter_v_pred'],
            'inter_v',
        ))
    return all_metrics


def print_metrics_summary(metrics: Dict[str, np.ndarray], save_path: Optional[str] = None):
    """Print and optionally save a compact aggregate metric summary."""

    lines = []
    lines.append('=' * 80)
    lines.append('Evaluation Metrics Summary')
    lines.append('=' * 80)

    for var_name, var_label in [
        ('inter_u', 'Inter-story Drift'),
        ('inter_v', 'Inter-story Velocity'),
    ]:
        if f'{var_name}_corr' not in metrics:
            continue
        lines.append(f'\n--- {var_label} ---')
        metric_names = [
            (f'{var_name}_corr', 'Correlation', 'higher'),
            (f'{var_name}_r2', 'R2', 'higher'),
            (f'{var_name}_rmse', 'RMSE', 'lower'),
            (f'{var_name}_mae', 'MAE', 'lower'),
            (f'{var_name}_peak_error', 'Peak Error', 'lower'),
            (f'{var_name}_spectral_rmse', 'Spectral RMSE', 'lower'),
            (f'{var_name}_composite', 'Composite', 'higher'),
        ]

        for key, label, direction in metric_names:
            vals = metrics[key]
            lines.append(
                f"  {label:20s} ({direction:6s}) "
                f"mean={np.mean(vals):10.6f}  "
                f"std={np.std(vals):10.6f}  "
                f"min={np.min(vals):10.6f}  "
                f"max={np.max(vals):10.6f}"
            )

    lines.append('\n' + '=' * 80)

    text = '\n'.join(lines)
    try:
        print(text)
    except UnicodeEncodeError:
        console_encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
        safe_text = text.encode(console_encoding, errors='replace').decode(console_encoding)
        print(safe_text)

    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f'\nMetrics saved to: {save_path}')

    return text
