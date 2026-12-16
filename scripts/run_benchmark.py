import argparse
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

from ost_fuse.calibration import calibrate_1d_stream, calibrate_2d_stream, log_damped_fusion
from ost_fuse.data import (
    LazyWindowDataset,
    causal_pad,
    ensure_tsbad_m,
    prepare_chronological_splits,
    select_primary_20,
)
from ost_fuse.metrics import evaluate_metrics
from ost_fuse.model import OSTConfig, OSTFuse, initialize_global_eigh, set_seed

try:
    from TSB_AD.evaluation.metrics import get_metrics as tsbad_get_metrics
except Exception:
    tsbad_get_metrics = None


def infer_branch_streams(model: OSTFuse, series: np.ndarray, cfg: OSTConfig, device: torch.device):
    model.eval()
    padded = causal_pad(series, cfg.window_size)
    ds = LazyWindowDataset(padded, cfg.window_size, stride=1)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    perp_chunks, par_chunks, raw_chunks = [], [], []
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            _, p_perp, p_par, (_, _, e_raw) = model(xb)
            perp_chunks.append(p_perp.cpu().numpy())
            par_chunks.append(p_par.cpu().numpy())
            raw_chunks.append(e_raw.abs().cpu().numpy())
    return (
        np.concatenate(perp_chunks, axis=0),
        np.concatenate(par_chunks, axis=0),
        np.concatenate(raw_chunks, axis=0),
    )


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
    model = OSTFuse(
        window_size=cfg.window_size,
        num_channels=n_ch,
        rank_ratio=cfg.rank_ratio,
        d_model=cfg.d_model,
        dilations=cfg.dilations,
        use_fft=cfg.use_fft,
        heteroscedastic=cfg.heteroscedastic,
    ).to(device)

    if use_eigh_init:
        initialize_global_eigh(model, tr_norm)

    ds_tr = LazyWindowDataset(tr_norm, cfg.window_size, stride=1)
    if len(ds_tr) < 8:
        ds_tr = LazyWindowDataset(causal_pad(tr_norm, cfg.window_size), cfg.window_size, stride=1)
    loader = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    for _ in range(cfg.epochs):
        for xb in loader:
            xb = xb.to(device)
            opt.zero_grad()
            loss, _, _, _ = model(xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    tr_perp, tr_par, tr_raw = infer_branch_streams(model, tr_norm, cfg, device)
    va_perp, va_par, va_raw = infer_branch_streams(model, hold_norm, cfg, device)
    te_perp, te_par, te_raw = infer_branch_streams(model, eval_norm, cfg, device)
    runtime_sec = float(time.perf_counter() - t0)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    )

    par_tr, par_va, par_te = (tr_par, va_par, te_par) if use_orthogonal_projection else (tr_raw, va_raw, te_raw)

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
        "runtime_sec": runtime_sec,
        "peak_vram_mb": peak_vram_mb,
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def run_benchmark(work_dir: str, output_dir: str, seeds: list[int], run_ablations: bool = True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extract_dir = ensure_tsbad_m(work_dir)
    datasets = select_primary_20(extract_dir)
    os.makedirs(output_dir, exist_ok=True)

    ablation_specs = [
        ("ab_SubspaceOnly", dict(branch_mode="subspace")),
        ("ab_TemporalOnly", dict(branch_mode="temporal")),
        ("ab_LinearGauss", dict(nu=float("inf"))),
        ("ab_NoDilation", dict(dilations=(1, 1, 1))),
        ("ab_NoFFT", dict(use_fft=False)),
        ("ab_NoEighInit", dict(use_eigh_init=False)),
        ("ab_NoCalibration", dict(use_calibration=False)),
        ("ab_NoOrthProj", dict(use_orthogonal_projection=False)),
    ]

    records = []
    for split_group, fam, tag, fname, train_raw, eval_raw, eval_y in datasets:
        _, _, tr_norm, hold_norm, eval_norm = prepare_chronological_splits(train_raw, eval_raw)
        for seed in seeds:
            cfg = OSTConfig(seed=seed)
            out = score_ost_fuse(tr_norm, hold_norm, eval_norm, cfg, device)
            metrics = evaluate_metrics(out["score"], eval_y, tsbad_fn=tsbad_get_metrics)
            records.append(
                {
                    "model": "OST-Fuse",
                    "seed": seed,
                    "split": split_group,
                    "family": fam,
                    "tag": tag,
                    "filename": fname,
                    "n_channels": int(tr_norm.shape[1]),
                    "runtime_sec": out["runtime_sec"],
                    "peak_vram_mb": out["peak_vram_mb"],
                    "n_params": out["n_params"],
                    "metrics": metrics,
                }
            )
            print(f"[OST-Fuse seed={seed}] {tag:14s} VUS-PR={metrics['vus_pr']:.4f} VUS-ROC={metrics['vus_roc']:.4f}")

        if run_ablations:
            for ab_name, kwargs in ablation_specs:
                cfg = OSTConfig(seed=42, dilations=kwargs.get("dilations", (1, 3, 9)), use_fft=kwargs.get("use_fft", True))
                out = score_ost_fuse(
                    tr_norm,
                    hold_norm,
                    eval_norm,
                    cfg,
                    device,
                    branch_mode=kwargs.get("branch_mode", "fused"),
                    nu=kwargs.get("nu", 1.0),
                    use_eigh_init=kwargs.get("use_eigh_init", True),
                    use_calibration=kwargs.get("use_calibration", True),
                    use_orthogonal_projection=kwargs.get("use_orthogonal_projection", True),
                )
                metrics = evaluate_metrics(out["score"], eval_y, tsbad_fn=tsbad_get_metrics)
                records.append(
                    {
                        "model": ab_name,
                        "seed": 42,
                        "split": split_group,
                        "family": fam,
                        "tag": tag,
                        "filename": fname,
                        "n_channels": int(tr_norm.shape[1]),
                        "runtime_sec": out["runtime_sec"],
                        "peak_vram_mb": out["peak_vram_mb"],
                        "n_params": out["n_params"],
                        "metrics": metrics,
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
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44], help="Random seeds for OST-Fuse.")
    parser.add_argument("--no-ablations", action="store_true", help="Skip ablation configurations.")
    args = parser.parse_args()
    run_benchmark(args.work_dir, args.output_dir, args.seeds, run_ablations=not args.no_ablations)
