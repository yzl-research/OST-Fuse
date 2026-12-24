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


def measure_orthogonality_amp_vs_fp32(tr_norm: np.ndarray, hold_norm: np.ndarray, eval_norm: np.ndarray, device: torch.device) -> dict:
    """Compare max |cos(e_perp, e_par)| and |dot| between FP16 AMP and strict FP32 evaluation."""
    results = {}
    for label, amp_eval in (("fp32_eval", False), ("fp16_amp_eval", True)):
        if amp_eval and device.type != "cuda":
            results[label] = {"status": "skipped_no_cuda"}
            continue
        cfg = OSTConfig(seed=42)
        set_seed(42)
        model = OSTFuse(window_size=cfg.window_size, num_channels=tr_norm.shape[1]).to(device)
        initialize_global_eigh(model, tr_norm)
        model.eval()
        max_cos, max_dot = 0.0, 0.0
        with torch.no_grad():
            for i in range(0, len(eval_norm) - cfg.window_size + 1, 256):
                batch = np.stack([eval_norm[j : j + cfg.window_size] for j in range(i, min(i + 256, len(eval_norm) - cfg.window_size + 1))])
                xb = torch.from_numpy(batch).to(device)
                with torch.amp.autocast(device_type=device.type, enabled=amp_eval):
                    _, _, _, (e_perp, e_par, _) = model(xb)
                ep = e_perp.double()
                ea = e_par.double()
                dots = (ep * ea).sum(dim=1).abs()
                norms = (ep.norm(dim=1) * ea.norm(dim=1)).clamp_min(1e-12)
                max_dot = max(max_dot, float(dots.max().item()))
                max_cos = max(max_cos, float((dots / norms).max().item()))
        results[label] = {"max_abs_dot": max_dot, "max_abs_cos": max_cos}
    return results


def diagnose_smap5_ulp(z_perp_peak: float = 399976.5, z_par_val: float = 0.9165) -> dict:
    """Compare IEEE-754 float32 vs float64 quadratic fusion around an extreme spike."""
    zp32 = np.float32(0.5) * (np.float32(z_perp_peak) ** 2)
    za32 = np.float32(0.5) * (np.float32(z_par_val) ** 2)
    ulp32 = float(np.spacing(zp32))
    zp64 = 0.5 * (float(z_perp_peak) ** 2)
    za64 = 0.5 * (float(z_par_val) ** 2)
    return {
        "z_perp_sq_half_f32": float(zp32),
        "ulp_f32": ulp32,
        "swallowed_in_f32": bool(np.float32(zp32 + za32) == zp32),
        "delta_preserved_f64": float((zp64 + za64) - zp64),
    }


def run_decoupling_suite(
    work_dir: str,
    output_dir: str,
    seeds: list[int],
    measure_ortho: bool = False,
    smap5_ulp: bool = False,
):
    extract_dir = ensure_tsbad_m(work_dir)
    datasets = select_primary_20(extract_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary = {
        "orthogonality": [],
        "pca_inductive_decoupling": [],
        "naive_fusion": [],
        "stiefel_controls": [],
        "ortho_amp_vs_fp32": [],
        "smap5_ulp_diagnostic": diagnose_smap5_ulp() if smap5_ulp else None,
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

        # Additional Table 8 decoupling baselines (standalone + naive PCA2D fusion)
        try:
            from TSB_AD.HP_list import Optimal_Multi_algo_HP_dict
            from TSB_AD.model_wrapper import run_Semisupervise_AD

            for bname in ("LSTMAD", "CNN", "USAD"):
                set_seed(42)
                hp = dict(Optimal_Multi_algo_HP_dict.get(bname, {}))
                s_tr_b = np.asarray(run_Semisupervise_AD(bname, tr_norm, tr_norm[::cal_stride], **hp), dtype=np.float64).reshape(-1)
                s_va_b = np.asarray(run_Semisupervise_AD(bname, tr_norm, val_ctx, **hp), dtype=np.float64).reshape(-1)
                s_te_b = np.asarray(run_Semisupervise_AD(bname, tr_norm, eval_norm, **hp), dtype=np.float64).reshape(-1)
                z_b = calibrate_1d_stream(s_tr_b, s_va_b, s_te_b)
                summary["naive_fusion"].append(
                    {
                        "tag": tag,
                        "pair": f"{bname}_1D_Cal",
                        "metrics": evaluate_metrics(z_b, eval_y, tsbad_fn=tsbad_get_metrics, sw=sw),
                    }
                )
                if bname in ("CNN", "LSTMAD"):
                    m_nf = evaluate_metrics(log_damped_fusion(z_2d, z_b, nu=1.0), eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
                    summary["naive_fusion"].append({"tag": tag, "pair": f"PCA2D+{bname}", "metrics": m_nf})
        except Exception:
            pass

        if measure_ortho:
            summary["ortho_amp_vs_fp32"].append(
                {"tag": tag, **measure_orthogonality_amp_vs_fp32(tr_norm, hold_norm, eval_norm, device)}
            )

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
    parser.add_argument(
        "--measure-ortho",
        action="store_true",
        help="Measure FP16 AMP vs strict FP32 orthogonality residuals across Primary-20.",
    )
    parser.add_argument(
        "--smap5-ulp",
        action="store_true",
        help="Record IEEE-754 float32 vs float64 quadratic fusion ULP diagnostics for SMAP_5.",
    )
    args = parser.parse_args()
    run_decoupling_suite(
        args.work_dir,
        args.output_dir,
        args.seeds,
        measure_ortho=args.measure_ortho,
        smap5_ulp=args.smap5_ulp,
    )
