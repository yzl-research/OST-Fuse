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
from ost_fuse.metrics import compute_official_sw, evaluate_metrics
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
        u = model.subspace.get_basis().detach().cpu().numpy()
        return float(np.max(np.abs(u.T @ u - np.eye(u.shape[1]))))


def pca_channel_residual_matrix(tr_norm: np.ndarray, target_norm: np.ndarray, n_comp: int):
    stride = max(1, len(tr_norm) // 10000)
    x_sub = tr_norm[::stride].astype(np.float64)
    mu = x_sub.mean(axis=0, keepdims=True)
    xc = x_sub - mu
    cov = (xc.T @ xc) / max(1, len(xc) - 1) + 1e-5 * np.eye(tr_norm.shape[1])
    vals, vecs = np.linalg.eigh(cov)
    u = vecs[:, np.argsort(vals)[::-1][:n_comp]]
    diff = target_norm.astype(np.float64) - mu
    return np.abs(diff - (diff @ u) @ u.T)


def run_decoupling_suite(work_dir: str, output_dir: str, seeds: list[int]):
    extract_dir = ensure_tsbad_m(work_dir)
    datasets = select_primary_20(extract_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary = {
        "orthogonality": [],
        "pca_inductive_decoupling": [],
        "naive_fusion": [],
        "stiefel_controls": [],
    }

    for _, _, tag, _, train_raw, eval_raw, eval_y in datasets:
        _, _, tr_norm, hold_norm, eval_norm = prepare_chronological_splits(train_raw, eval_raw)
        sw = compute_official_sw(train_raw)
        n_ch = tr_norm.shape[1]
        n_comp = max(1, min(n_ch - 1, int(n_ch * 0.25))) if n_ch > 1 else 1
        summary["orthogonality"].append(
            {"tag": tag, "stiefel_max_err": verify_stiefel_orthogonality(tr_norm, device)}
        )

        # 1. Integer-rank PCA_Inductive decoupling using exact val_with_ctx calibration
        val_ctx = np.concatenate([tr_norm[-99:], hold_norm], axis=0)
        cal_stride = max(1, (len(tr_norm) - 100) // 1000)

        set_seed(42)
        clf_pca = PyOD_PCA(n_components=n_comp)
        clf_pca.fit(tr_norm)
        s_tr_1d = clf_pca.decision_function(tr_norm[::cal_stride])
        s_va_1d = clf_pca.decision_function(val_ctx)
        s_te_1d = clf_pca.decision_function(eval_norm)
        z_1d = calibrate_1d_stream(s_tr_1d, s_va_1d, s_te_1d)
        r_tr = pca_channel_residual_matrix(tr_norm, tr_norm[::cal_stride], n_comp)
        r_va = pca_channel_residual_matrix(tr_norm, val_ctx, n_comp)
        r_te = pca_channel_residual_matrix(tr_norm, eval_norm, n_comp)
        z_2d = calibrate_2d_stream(r_tr, r_va, r_te)

        summary["pca_inductive_decoupling"].append(
            {
                "tag": tag,
                "n_components": n_comp,
                "sliding_window": sw,
                "native": evaluate_metrics(s_te_1d, eval_y, tsbad_fn=tsbad_get_metrics, sw=sw),
                "cal_1d": evaluate_metrics(z_1d, eval_y, tsbad_fn=tsbad_get_metrics, sw=sw),
                "cal_2d": evaluate_metrics(z_2d, eval_y, tsbad_fn=tsbad_get_metrics, sw=sw),
            }
        )

        # 2. Naive fusion baseline paired with PCA_Inductive 2D residual
        set_seed(42)
        ae = AutoEncoder(
            batch_size=128,
            epochs=50,
            lr=1e-3,
            hidden_neurons=[max(32, n_ch), 16, 16, max(32, n_ch)],
        )
        ae.fit(tr_norm)
        z_ae = calibrate_1d_stream(
            ae.decision_function(tr_norm[::cal_stride]),
            ae.decision_function(val_ctx),
            ae.decision_function(eval_norm),
        )
        m_naive_ae = evaluate_metrics(
            log_damped_fusion(z_2d, z_ae, nu=1.0), eval_y, tsbad_fn=tsbad_get_metrics, sw=sw
        )
        summary["naive_fusion"].append({"tag": tag, "pair": "PCA2D+AE", "metrics": m_naive_ae})

        # 3. 3-seed Stiefel adaptation, frozen-U0, and stop-gradient controls
        variants = [
            ("OST_Fuse", dict(trainable_u=True, stop_grad_u=True, heteroscedastic=False)),
            ("ab_FrozenU0", dict(trainable_u=False, stop_grad_u=True, heteroscedastic=False)),
            ("ab_FrozenU0_Hetero", dict(trainable_u=False, stop_grad_u=True, heteroscedastic=True)),
            ("ab_NoStopGrad", dict(trainable_u=True, stop_grad_u=False, heteroscedastic=False)),
        ]
        for vname, vkwargs in variants:
            for seed in seeds:
                cfg = OSTConfig(seed=seed, **vkwargs)
                out = score_ost_fuse(tr_norm, hold_norm, eval_norm, cfg, device)
                summary["stiefel_controls"].append(
                    {
                        "tag": tag,
                        "variant": vname,
                        "seed": seed,
                        "sin_theta_fro": out["sin_theta_fro"],
                        "metrics": evaluate_metrics(
                            out["score"], eval_y, tsbad_fn=tsbad_get_metrics, sw=sw
                        ),
                    }
                )

        print(
            f"[Decoupling] {tag:14s} PCA_Ind(r={n_comp}) "
            f"Native={summary['pca_inductive_decoupling'][-1]['native']['vus_pr']:.4f}"
        )

    out_path = os.path.join(output_dir, "decoupling_run.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved decoupling verification results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run calibration decoupling and 3-seed Stiefel control experiments."
    )
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2025])
    args = parser.parse_args()
    run_decoupling_suite(args.work_dir, args.output_dir, args.seeds)
