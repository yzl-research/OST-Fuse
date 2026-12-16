import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from pyod.models.pca import PCA as PyOD_PCA

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ost_fuse.calibration import calibrate_1d_stream, calibrate_2d_stream, log_damped_fusion
from ost_fuse.data import ensure_tsbad_m, prepare_chronological_splits, select_primary_20
from ost_fuse.metrics import evaluate_metrics
from ost_fuse.model import OSTConfig, OSTFuse, initialize_global_eigh, set_seed
from scripts.run_benchmark import score_ost_fuse

try:
    from TSB_AD.evaluation.metrics import get_metrics as tsbad_get_metrics
    from TSB_AD.models.AutoEncoder import AutoEncoder
except Exception:
    tsbad_get_metrics = None


def verify_stiefel_orthogonality(tr_norm: np.ndarray, device: torch.device) -> float:
    set_seed(42)
    model = OSTFuse(window_size=100, num_channels=tr_norm.shape[1]).to(device)
    initialize_global_eigh(model, tr_norm)
    with torch.no_grad():
        u = model.subspace.basis.weight.detach().cpu().numpy()
        return float(np.max(np.abs(u.T @ u - np.eye(u.shape[1]))))


def pca_channel_residual_matrix(tr_norm: np.ndarray, eval_norm: np.ndarray, n_comp: int):
    mu = tr_norm.mean(axis=0, keepdims=True)
    cov = np.cov((tr_norm - mu).T) + 1e-5 * np.eye(tr_norm.shape[1])
    vals, vecs = np.linalg.eigh(cov)
    u = vecs[:, np.argsort(vals)[::-1][:n_comp]]
    diff = eval_norm - mu
    return np.abs(diff - (diff @ u) @ u.T)


def run_decoupling_suite(work_dir: str, output_dir: str):
    extract_dir = ensure_tsbad_m(work_dir)
    datasets = select_primary_20(extract_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary = {"orthogonality": [], "pca_inductive_decoupling": [], "naive_fusion": [], "homoscedastic": []}

    for split_group, fam, tag, fname, train_raw, eval_raw, eval_y in datasets:
        _, _, tr_norm, hold_norm, eval_norm = prepare_chronological_splits(train_raw, eval_raw)
        n_ch = tr_norm.shape[1]
        n_comp = max(1, min(n_ch - 1, int(n_ch * 0.25))) if n_ch > 1 else 1
        summary["orthogonality"].append({"tag": tag, "stiefel_max_err": verify_stiefel_orthogonality(tr_norm, device)})

        # 1. Integer-rank PCA_Inductive decoupling
        set_seed(42)
        clf_pca = PyOD_PCA(n_components=n_comp)
        clf_pca.fit(tr_norm)
        s_tr_1d = clf_pca.decision_function(tr_norm)
        s_va_1d = clf_pca.decision_function(hold_norm)
        s_te_1d = clf_pca.decision_function(eval_norm)
        z_1d = calibrate_1d_stream(s_tr_1d, s_va_1d, s_te_1d)
        r_tr = pca_channel_residual_matrix(tr_norm, tr_norm, n_comp)
        r_va = pca_channel_residual_matrix(tr_norm, hold_norm, n_comp)
        r_te = pca_channel_residual_matrix(tr_norm, eval_norm, n_comp)
        z_2d = calibrate_2d_stream(r_tr, r_va, r_te)

        summary["pca_inductive_decoupling"].append(
            {
                "tag": tag,
                "n_components": n_comp,
                "native": evaluate_metrics(s_te_1d, eval_y, tsbad_fn=tsbad_get_metrics),
                "cal_1d": evaluate_metrics(z_1d, eval_y, tsbad_fn=tsbad_get_metrics),
                "cal_2d": evaluate_metrics(z_2d, eval_y, tsbad_fn=tsbad_get_metrics),
            }
        )

        # 2. Naive fusion baselines paired with PCA_Inductive 2D residual
        set_seed(42)
        ae = AutoEncoder(batch_size=128, epochs=25, lr=1e-3, hidden_neurons=[max(32, n_ch), 16, 16, max(32, n_ch)])
        ae.fit(tr_norm)
        z_ae = calibrate_1d_stream(ae.decision_function(tr_norm), ae.decision_function(hold_norm), ae.decision_function(eval_norm))
        m_naive_ae = evaluate_metrics(log_damped_fusion(z_2d, z_ae, nu=1.0), eval_y, tsbad_fn=tsbad_get_metrics)
        summary["naive_fusion"].append({"tag": tag, "pair": "PCA2D+AE", "metrics": m_naive_ae})

        # 3. Homoscedastic 3-seed control
        for seed in (42, 43, 44):
            cfg = OSTConfig(seed=seed, heteroscedastic=False)
            out = score_ost_fuse(tr_norm, hold_norm, eval_norm, cfg, device)
            summary["homoscedastic"].append(
                {
                    "tag": tag,
                    "seed": seed,
                    "metrics": evaluate_metrics(out["score"], eval_y, tsbad_fn=tsbad_get_metrics),
                }
            )

        print(f"[Decoupling] {tag:14s} PCA_Ind(n_comp={n_comp}) Native={summary['pca_inductive_decoupling'][-1]['native']['vus_pr']:.4f}")

    out_path = os.path.join(output_dir, "decoupling_run.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved decoupling verification results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run calibration decoupling and homoscedastic control experiments.")
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--output-dir", default="./results")
    args = parser.parse_args()
    run_decoupling_suite(args.work_dir, args.output_dir)
