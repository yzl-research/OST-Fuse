import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ost_fuse.calibration import (
    calibrate_1d_stream,
    calibrate_2d_stream,
    log_damped_fusion,
    log_damped_single,
)
from ost_fuse.data import (
    LazyWindowDataset,
    causal_pad,
    ensure_tsbad_m,
    prepare_chronological_splits,
    select_primary_20,
)
from ost_fuse.metrics import compute_official_sw, evaluate_metrics
from ost_fuse.model import (
    OSTConfig,
    OSTFuse,
    initialize_global_eigh,
    principal_angle_drift_fro,
    set_seed,
)

try:
    from TSB_AD.evaluation.metrics import get_metrics as tsbad_get_metrics
except Exception:
    tsbad_get_metrics = None


def infer_branch_streams(
    model: OSTFuse,
    series: np.ndarray,
    cfg: OSTConfig,
    device: torch.device,
    stride: int = 1,
    already_padded: bool = False,
):
    model.eval()
    arr = series if already_padded else causal_pad(series, cfg.window_size)
    ds = LazyWindowDataset(arr, cfg.window_size, stride=stride)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    perp_chunks, par_chunks, raw_chunks = [], [], []
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device, non_blocking=False)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                _, p_perp, p_par, (_, _, e_raw) = model(xb)
            perp_chunks.append(p_perp.float().cpu().numpy())
            par_chunks.append(p_par.float().cpu().numpy())
            raw_chunks.append(e_raw.abs().float().cpu().numpy())
    return (
        np.concatenate(perp_chunks, axis=0),
        np.concatenate(par_chunks, axis=0),
        np.concatenate(raw_chunks, axis=0),
    )


def static_mahalanobis_stream(tr_norm: np.ndarray, va_norm: np.ndarray, te_norm: np.ndarray) -> np.ndarray:
    stride = max(1, len(tr_norm) // 10000)
    x_sub = tr_norm[::stride].astype(np.float64)
    mu = x_sub.mean(axis=0, keepdims=True)
    xc = x_sub - mu
    cov = (xc.T @ xc) / max(1, len(xc) - 1) + 1e-3 * np.eye(x_sub.shape[1])
    prec = np.linalg.inv(cov)

    def _dist(arr: np.ndarray) -> np.ndarray:
        d = arr.astype(np.float64) - mu
        return np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", d, prec, d)))

    return calibrate_1d_stream(_dist(tr_norm), _dist(va_norm), _dist(te_norm))


def score_ost_fuse(
    tr_norm: np.ndarray,
    hold_norm: np.ndarray,
    eval_norm: np.ndarray,
    cfg: OSTConfig,
    device: torch.device,
    branch_mode: str = "fused",
    nu: float = 1.0,
    use_eigh_init: bool = True,
    use_calibration: bool = True,
    use_orthogonal_projection: bool = True,
):
    set_seed(cfg.seed)
    n_ch = tr_norm.shape[1]
    batch_size = 64 if n_ch > 100 else cfg.batch_size
    model = OSTFuse(
        window_size=cfg.window_size,
        num_channels=n_ch,
        rank_ratio=cfg.rank_ratio,
        d_model=cfg.d_model,
        dilations=cfg.dilations,
        use_fft=cfg.use_fft,
        heteroscedastic=cfg.heteroscedastic,
        trainable_u=cfg.trainable_u,
        stop_grad_u=cfg.stop_grad_u,
        project_temporal=cfg.project_temporal,
        narrow_2layer=cfg.narrow_2layer,
        force_min_rank1=cfg.force_min_rank1,
        channel_chunk_size=cfg.channel_chunk_size,
    ).to(device)

    u_init = initialize_global_eigh(model, tr_norm) if use_eigh_init else None

    tr_stride = min(10, max(1, (len(tr_norm) - cfg.window_size) // 256))
    cal_stride = max(1, (len(tr_norm) - cfg.window_size) // 1000)

    tr_src = tr_norm if len(tr_norm) >= cfg.window_size else causal_pad(tr_norm, cfg.window_size)
    ds_tr = LazyWindowDataset(tr_src, cfg.window_size, stride=tr_stride)
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    val_ctx = np.concatenate([tr_src[-(cfg.window_size - 1) :], hold_norm], axis=0)
    ds_va = LazyWindowDataset(val_ctx, cfg.window_size, stride=1)
    loader_va = DataLoader(ds_va, batch_size=256, shuffle=False)

    basis_params = [p for n, p in model.named_parameters() if "subspace.basis" in n]
    other_params = [p for n, p in model.named_parameters() if "subspace.basis" not in n]
    if model.subspace.rank > 0 and cfg.trainable_u:
        assert len(basis_params) > 0, "Expected trainable Stiefel basis parameters in subspace.basis"
    param_groups = []
    if basis_params:
        param_groups.append({"params": basis_params, "weight_decay": 0.0})
    param_groups.append({"params": other_params, "weight_decay": cfg.weight_decay})

    opt = torch.optim.AdamW(param_groups, lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_amp = device.type == "cuda" and cfg.use_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    best_val = float("inf")
    best_state = None
    for _ in range(cfg.epochs):
        model.train()
        for xb in loader_tr:
            xb = xb.to(device, non_blocking=False)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss, _, _, _ = model(xb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        scheduler.step()

        model.eval()
        val_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for xb in loader_va:
                xb = xb.to(device, non_blocking=False)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    vloss, _, _, _ = model(xb)
                bsz = len(xb)
                val_sum += float(vloss.item()) * bsz
                val_n += bsz
        mean_val = val_sum / val_n if val_n > 0 else float("inf")
        if mean_val < best_val:
            best_val = mean_val
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    train_sec = float(time.perf_counter() - t0)

    t1 = time.perf_counter()
    tr_perp, tr_par, tr_raw = infer_branch_streams(model, tr_norm, cfg, device, stride=cal_stride)
    va_perp, va_par, va_raw = infer_branch_streams(model, val_ctx, cfg, device, stride=1, already_padded=True)
    te_perp, te_par, te_raw = infer_branch_streams(model, eval_norm, cfg, device, stride=1)
    infer_sec = float(time.perf_counter() - t1)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    )

    with torch.no_grad():
        basis = model.subspace.get_basis()
        u_learned = basis.detach().cpu().to(torch.float64).numpy() if basis is not None else None
    sin_theta = (
        principal_angle_drift_fro(u_learned, np.asarray(u_init, dtype=np.float64))
        if (u_init is not None and u_learned is not None)
        else 0.0
    )

    par_tr, par_va, par_te = (
        (tr_par, va_par, te_par) if (use_orthogonal_projection and cfg.project_temporal) else (tr_raw, va_raw, te_raw)
    )

    if model.subspace.rank == 0:
        z_perp = np.zeros(len(te_par), dtype=np.float64)
        z_par = calibrate_2d_stream(par_tr, par_va, par_te) if use_calibration else calibrate_1d_stream(
            np.sqrt(np.mean(np.asarray(par_tr, dtype=np.float64) ** 2, axis=1)),
            np.sqrt(np.mean(np.asarray(par_va, dtype=np.float64) ** 2, axis=1)),
            np.sqrt(np.mean(np.asarray(par_te, dtype=np.float64) ** 2, axis=1)),
        )
        score = z_par if branch_mode == "temporal" else log_damped_single(z_par, nu=nu)
    else:
        if use_calibration:
            z_perp = calibrate_2d_stream(tr_perp, va_perp, te_perp)
            z_par = calibrate_2d_stream(par_tr, par_va, par_te)
        else:
            z_perp = calibrate_1d_stream(
                np.sqrt(np.mean(tr_perp ** 2, axis=1)),
                np.sqrt(np.mean(va_perp ** 2, axis=1)),
                np.sqrt(np.mean(te_perp ** 2, axis=1)),
            )
            z_par = calibrate_1d_stream(
                np.sqrt(np.mean(par_tr ** 2, axis=1)),
                np.sqrt(np.mean(par_va ** 2, axis=1)),
                np.sqrt(np.mean(par_te ** 2, axis=1)),
            )
        if branch_mode == "subspace":
            score = z_perp
        elif branch_mode == "temporal":
            score = z_par
        else:
            score = log_damped_fusion(z_perp, z_par, nu=nu)

    return {
        "score": score,
        "z_perp": z_perp,
        "z_par": z_par,
        "train_sec": train_sec,
        "infer_sec": infer_sec,
        "runtime_sec": train_sec + infer_sec,
        "peak_vram_mb": peak_vram_mb,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "sin_theta_fro": sin_theta,
    }


def run_benchmark(
    work_dir: str,
    output_dir: str,
    seeds: list[int],
    run_ablations: bool = True,
    channel_chunk_size: int = 512,
    export_case_traces: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extract_dir = ensure_tsbad_m(work_dir)
    datasets = select_primary_20(extract_dir)
    os.makedirs(output_dir, exist_ok=True)

    ablation_specs = [
        ("ab_SubspaceOnly", dict(branch_mode="subspace")),
        ("ab_TemporalOnly", dict(branch_mode="temporal")),
        ("ab_UnprojTemporal", dict(branch_mode="temporal", project_temporal=False, use_orthogonal_projection=False)),
        ("ab_UnprojFusion", dict(project_temporal=False, use_orthogonal_projection=False)),
        ("ab_GaussianRMS", dict(nu=float("inf"))),
        ("ab_NoDilation", dict(dilations=(1, 1, 1))),
        ("ab_PlusFFT", dict(use_fft=True)),
        ("ab_RandInit", dict(use_eigh_init=False)),
        ("ab_PlusHeteroNLL", dict(heteroscedastic=True)),
        ("ab_NarrowConv_RF7", dict(narrow_2layer=True)),
        ("ab_FrozenU0", dict(trainable_u=False)),
        ("ab_FrozenU0_Hetero", dict(trainable_u=False, heteroscedastic=True)),
        ("ab_FrozenU0_Narrow2L", dict(trainable_u=False, narrow_2layer=True)),
        ("ab_NoStopGrad", dict(stop_grad_u=False)),
        ("ab_PlusStaticMah_3Branch", dict(add_static_mahalanobis=True)),
    ]

    records = []
    for split_group, fam, tag, fname, train_raw, eval_raw, eval_y in datasets:
        _, _, tr_norm, hold_norm, eval_norm = prepare_chronological_splits(train_raw, eval_raw)
        sw = compute_official_sw(train_raw)
        z_mah = static_mahalanobis_stream(tr_norm, hold_norm, eval_norm) if run_ablations else None
        for seed in seeds:
            cfg = OSTConfig(seed=seed, channel_chunk_size=channel_chunk_size)
            out = score_ost_fuse(tr_norm, hold_norm, eval_norm, cfg, device)
            if export_case_traces and seed == 42 and tag in ("SMAP", "Daphnet", "SMD_2"):
                trace_path = os.path.join(output_dir, f"case_trace_{tag}_s42.npz")
                np.savez_compressed(
                    trace_path,
                    z_perp=out["z_perp"],
                    z_par=out["z_par"],
                    score=out["score"],
                    label=eval_y,
                )
            metrics = evaluate_metrics(out["score"], eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
            records.append(
                {
                    "model": "OST-Fuse",
                    "seed": seed,
                    "split": split_group,
                    "family": fam,
                    "tag": tag,
                    "filename": fname,
                    "n_channels": int(tr_norm.shape[1]),
                    "sliding_window": sw,
                    "train_sec": out["train_sec"],
                    "infer_sec": out["infer_sec"],
                    "runtime_sec": out["runtime_sec"],
                    "peak_vram_mb": out["peak_vram_mb"],
                    "n_params": out["n_params"],
                    "sin_theta_fro": out["sin_theta_fro"],
                    "metrics": metrics,
                }
            )
            print(
                f"[OST-Fuse seed={seed}] {tag:14s} VUS-PR={metrics['vus_pr']:.4f} "
                f"VUS-ROC={metrics['vus_roc']:.4f} sinT={out['sin_theta_fro']:.4f}"
            )

            if run_ablations:
                for ab_name, kwargs in ablation_specs:
                    if kwargs.get("add_static_mahalanobis"):
                        sc_ab = (
                            np.log1p(out["z_perp"] ** 2)
                            + np.log1p(out["z_par"] ** 2)
                            + np.log1p(z_mah ** 2)
                        )
                        metrics_ab = evaluate_metrics(sc_ab, eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
                        records.append(
                            {
                                "model": ab_name,
                                "seed": seed,
                                "split": split_group,
                                "family": fam,
                                "tag": tag,
                                "filename": fname,
                                "n_channels": int(tr_norm.shape[1]),
                                "sliding_window": sw,
                                "runtime_sec": out["runtime_sec"],
                                "peak_vram_mb": out["peak_vram_mb"],
                                "n_params": out["n_params"],
                                "sin_theta_fro": out["sin_theta_fro"],
                                "metrics": metrics_ab,
                            }
                        )
                        continue
                    cfg_ab = OSTConfig(
                        seed=seed,
                        dilations=kwargs.get("dilations", (1, 3, 9)),
                        use_fft=kwargs.get("use_fft", False),
                        heteroscedastic=kwargs.get("heteroscedastic", False),
                        trainable_u=kwargs.get("trainable_u", True),
                        stop_grad_u=kwargs.get("stop_grad_u", True),
                        project_temporal=kwargs.get("project_temporal", True),
                        narrow_2layer=kwargs.get("narrow_2layer", False),
                        force_min_rank1=kwargs.get("force_min_rank1", False),
                    )
                    out_ab = score_ost_fuse(
                        tr_norm,
                        hold_norm,
                        eval_norm,
                        cfg_ab,
                        device,
                        branch_mode=kwargs.get("branch_mode", "fused"),
                        nu=kwargs.get("nu", 1.0),
                        use_eigh_init=kwargs.get("use_eigh_init", True),
                        use_calibration=kwargs.get("use_calibration", True),
                        use_orthogonal_projection=kwargs.get("use_orthogonal_projection", True),
                    )
                    metrics_ab = evaluate_metrics(out_ab["score"], eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
                    records.append(
                        {
                            "model": ab_name,
                            "seed": seed,
                            "split": split_group,
                            "family": fam,
                            "tag": tag,
                            "filename": fname,
                            "n_channels": int(tr_norm.shape[1]),
                            "sliding_window": sw,
                            "runtime_sec": out_ab["runtime_sec"],
                            "peak_vram_mb": out_ab["peak_vram_mb"],
                            "n_params": out_ab["n_params"],
                            "sin_theta_fro": out_ab["sin_theta_fro"],
                            "metrics": metrics_ab,
                        }
                    )

    out_path = os.path.join(output_dir, "primary_20_ost_fuse_run.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"records": records}, f, indent=2)
    print(f"Saved {len(records)} records to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OST-Fuse primary 20-series benchmark and ablations.")
    parser.add_argument("--work-dir", default="./data_cache", help="Directory for TSB-AD-M dataset cache.")
    parser.add_argument("--output-dir", default="./results", help="Directory to write JSON outputs.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2025], help="Random seeds for OST-Fuse.")
    parser.add_argument("--no-ablations", action="store_true", help="Skip ablation configurations.")
    parser.add_argument(
        "--channel-chunk-size",
        type=int,
        default=512,
        help="Channel chunk size for temporal conv execution (512 default; 0 for unchunked mode).",
    )
    parser.add_argument(
        "--export-case-traces",
        action="store_true",
        help="Export seed=42 calibrated branch traces for SMAP, Daphnet, and SMD_2 (Fig. 7).",
    )
    args = parser.parse_args()
    run_benchmark(
        args.work_dir,
        args.output_dir,
        args.seeds,
        run_ablations=not args.no_ablations,
        channel_chunk_size=args.channel_chunk_size,
        export_case_traces=args.export_case_traces,
    )
