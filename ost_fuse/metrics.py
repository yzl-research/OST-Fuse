"""Evaluation metric wrappers around official TSB-AD surface and F1 metrics."""

import inspect

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def best_f1_no_pa(score: np.ndarray, label: np.ndarray) -> float:
    """Compute best point-wise F1 without point adjustment over a quantile grid."""
    label = (label > 0).astype(np.int32)
    if label.sum() == 0 or label.sum() == len(label):
        return 0.0
    thresholds = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 100)))
    best = 0.0
    for th in thresholds:
        pred = (score >= th).astype(np.int32)
        tp = int(((pred == 1) & (label == 1)).sum())
        if tp == 0:
            continue
        fp = int(((pred == 1) & (label == 0)).sum())
        fn = int(((pred == 0) & (label == 1)).sum())
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        if f1 > best:
            best = f1
    return float(best)


def compute_official_sw(train_arr: np.ndarray, default_sw: int = 50) -> int:
    """Estimate the TSB-AD sliding window length from the training split."""
    try:
        from TSB_AD.utils.slidingWindows import find_length_rank

        return int(max(4, find_length_rank(train_arr, rank=1)))
    except Exception:
        return int(default_sw)


def evaluate_metrics(
    score: np.ndarray,
    label: np.ndarray,
    tsbad_fn=None,
    sw: int = 50,
    allow_fallback: bool = False,
) -> dict:
    """Evaluate anomaly scores with TSB-AD metrics (requires tsbad_fn unless allow_fallback=True)."""
    if tsbad_fn is None and not allow_fallback:
        raise ImportError(
            "TSB_AD.evaluation.metrics.get_metrics is required for official VUS-PR/Affiliation-F1 "
            "evaluation; pass allow_fallback=True for approximate offline checks."
        )
    score = np.nan_to_num(np.asarray(score, dtype=np.float64).reshape(-1), nan=0.0, posinf=1e6, neginf=-1e6)
    label = (np.asarray(label).reshape(-1) > 0).astype(np.int32)
    auc_pr = float(average_precision_score(label, score)) if 0 < label.sum() < len(label) else 0.0
    roc_auc = float(roc_auc_score(label, score)) if 0 < label.sum() < len(label) else 0.5
    best_f1 = best_f1_no_pa(score, label)
    out = {
        "vus_pr": auc_pr,
        "vus_roc": roc_auc,
        "auc_pr": auc_pr,
        "auc_roc": roc_auc,
        "standard_f1": best_f1,
        "r_based_f1": best_f1,
        "affiliation_f1": best_f1,
        "metric_backend": "fallback_approx",
    }
    if tsbad_fn is not None:
        sig = inspect.signature(tsbad_fn)
        kwargs = {}
        if "slidingWindow" in sig.parameters:
            kwargs["slidingWindow"] = int(max(4, sw))
        if "pred" in sig.parameters:
            kwargs["pred"] = None
        res = tsbad_fn(score, label, **kwargs)
        if isinstance(res, dict):
            out["metric_backend"] = "TSB-AD"
            mapping = (
                ("VUS-PR", "vus_pr"),
                ("VUS-ROC", "vus_roc"),
                ("AUC-PR", "auc_pr"),
                ("AUC-ROC", "auc_roc"),
                ("Standard-F1", "standard_f1"),
                ("R-based-F1", "r_based_f1"),
                ("Affiliation-F", "affiliation_f1"),
            )
            for src_k, dst_k in mapping:
                if src_k in res and res[src_k] is not None:
                    out[dst_k] = float(res[src_k])
    return out
