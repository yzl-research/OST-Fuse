"""Two-stage float64 train/validation IQR calibration and log-energy score fusion."""

import numpy as np


def compute_val_stats_2d(tr_mat: np.ndarray, va_mat: np.ndarray):
    """Return validation median and floored combined train/val IQR per channel."""
    tr_mat = np.asarray(tr_mat, dtype=np.float64)
    va_mat = np.asarray(va_mat, dtype=np.float64)
    med = np.median(va_mat, axis=0, keepdims=True)
    iqr_tr = np.percentile(tr_mat, 75, axis=0, keepdims=True) - np.percentile(tr_mat, 25, axis=0, keepdims=True)
    iqr_va = np.percentile(va_mat, 75, axis=0, keepdims=True) - np.percentile(va_mat, 25, axis=0, keepdims=True)
    floor = max(0.05 * float(np.median(iqr_va)), 1e-3)
    scale = np.maximum(np.maximum(iqr_va, iqr_tr), floor)
    return med, scale


def compute_val_stats_1d(tr_vec: np.ndarray, va_vec: np.ndarray):
    """Return validation median and floored combined IQR / 90th-percentile scale."""
    tr_vec = np.asarray(tr_vec, dtype=np.float64)
    va_vec = np.asarray(va_vec, dtype=np.float64)
    med = float(np.median(va_vec))
    iqr_tr = float(np.percentile(tr_vec, 75) - np.percentile(tr_vec, 25))
    iqr_va = float(np.percentile(va_vec, 75) - np.percentile(va_vec, 25))
    upper_va = float(np.percentile(va_vec, 90) - med)
    scale = max(iqr_va, iqr_tr, upper_va, 1e-3)
    return med, scale


def reduce_channels(mat: np.ndarray, p: float = 2.0) -> np.ndarray:
    """Pool non-negative channel scores using the normalized L_p mean."""
    mat = np.asarray(mat, dtype=np.float64)
    return (np.mean(mat ** p, axis=1)) ** (1.0 / p)


def calibrate_2d_stream(tr_mat: np.ndarray, va_mat: np.ndarray, te_mat: np.ndarray) -> np.ndarray:
    """Apply Stage-1 channel standardization, ReLU, L2 pooling, and Stage-2 scaling."""
    tr_mat = np.asarray(tr_mat, dtype=np.float64)
    va_mat = np.asarray(va_mat, dtype=np.float64)
    te_mat = np.asarray(te_mat, dtype=np.float64)
    med, scale = compute_val_stats_2d(tr_mat, va_mat)
    r_tr = reduce_channels(np.maximum(0.0, (tr_mat - med) / scale), 2.0)
    r_va = reduce_channels(np.maximum(0.0, (va_mat - med) / scale), 2.0)
    r_te = reduce_channels(np.maximum(0.0, (te_mat - med) / scale), 2.0)
    m1, s1 = compute_val_stats_1d(r_tr, r_va)
    return np.maximum(0.0, (r_te - m1) / s1)


def calibrate_1d_stream(tr_vec: np.ndarray, va_vec: np.ndarray, te_vec: np.ndarray) -> np.ndarray:
    """Standardize a 1D score stream using frozen train/validation statistics."""
    tr_vec = np.asarray(tr_vec, dtype=np.float64)
    va_vec = np.asarray(va_vec, dtype=np.float64)
    te_vec = np.asarray(te_vec, dtype=np.float64)
    med, scale = compute_val_stats_1d(tr_vec, va_vec)
    return np.maximum(0.0, (te_vec - med) / scale)


def log_damped_single(z_val: np.ndarray, nu: float = 1.0) -> np.ndarray:
    """Apply Student-t negative log-density damping (quadratic energy when nu is inf)."""
    z_val = np.asarray(z_val, dtype=np.float64)
    if np.isinf(nu):
        return 0.5 * (z_val ** 2)
    return 0.5 * (nu + 1.0) * np.log1p((z_val ** 2) / nu)


def log_damped_fusion(z_perp: np.ndarray, z_par: np.ndarray, nu: float = 1.0) -> np.ndarray:
    """Sum damped spatial and temporal branch energies in float64 precision."""
    return log_damped_single(z_perp, nu) + log_damped_single(z_par, nu)
