"""Run the preprocessing, precision, decoupling, and AutoEncoder mechanism diagnostic suite.

Reproduces diagnostic_p20_full.json, diagnostic_b69_full.json, ae_mechanism_ablation.json,
and summarizes key statistics into diagnostic_summary.json.
"""

import argparse
import copy
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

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
    ensure_tsbad_m,
    fit_full_train_zscore,
    load_balanced_69,
    parse_tsbad_filename,
    prepare_chronological_splits,
    select_primary_20,
)
from ost_fuse.metrics import compute_official_sw, evaluate_metrics
from ost_fuse.model import OSTConfig, set_seed
from scripts.run_benchmark import infer_branch_streams, score_ost_fuse

try:
    from TSB_AD.evaluation.metrics import get_metrics as tsbad_get_metrics
    from TSB_AD.HP_list import Optimal_Multi_algo_HP_dict
    from TSB_AD.model_wrapper import run_Semisupervise_AD
except Exception:
    tsbad_get_metrics = None
    Optimal_Multi_algo_HP_dict = {}
    run_Semisupervise_AD = None


ZSCORE_P20_MODELS = ["AutoEncoder", "USAD", "OmniAnomaly", "TranAD", "FITS", "TimesNet", "AnomalyTransformer"]
ZSCORE_B69_MODELS = ["AutoEncoder", "USAD", "OmniAnomaly", "TranAD", "FITS"]
AE_COLLAPSE_FAMILIES = {"Exathlon", "GHL", "TAO", "SWaT", "PSM", "GECCO"}


def _align_score(raw_out, n_tr: int, n_te: int) -> np.ndarray:
    arr = np.asarray(raw_out, dtype=np.float64).reshape(-1)
    if len(arr) == n_tr + n_te:
        arr = arr[n_tr:]
    elif len(arr) > n_te:
        arr = arr[-n_te:]
    elif len(arr) < n_te:
        arr = np.pad(arr, (n_te - len(arr), 0), mode="edge")
    return np.nan_to_num(arr, nan=0.0, posinf=1e12, neginf=-1e12)


def _make_flat_windows(arr: np.ndarray, window_size: int) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    n, d = x.shape
    if n < window_size:
        x = np.concatenate([np.repeat(x[:1], window_size - n, axis=0), x], axis=0)
        n = window_size
    s0, s1 = x.strides
    view = np.lib.stride_tricks.as_strided(
        x, shape=(n - window_size + 1, window_size, d), strides=(s0, s0, s1)
    )
    return view.reshape(n - window_size + 1, window_size * d).copy()


def _row_minmax(x: np.ndarray) -> np.ndarray:
    from sklearn.preprocessing import MinMaxScaler
    return MinMaxScaler(feature_range=(0, 1)).fit_transform(np.asarray(x, dtype=np.float64).T).T


def _score_pairwise(model: nn.Module, x_np: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    from TSB_AD.utils.stat_models import pairwise_distances_no_broadcast
    x32 = np.ascontiguousarray(x_np, dtype=np.float32)
    dl = DataLoader(TensorDataset(torch.from_numpy(x32)), batch_size=max(256, batch_size), shuffle=False)
    model.eval()
    chunks = []
    with torch.no_grad():
        for (xb,) in dl:
            out = model(xb.to(device)).cpu().numpy()
            chunks.append(pairwise_distances_no_broadcast(xb.numpy(), out))
    return np.concatenate(chunks, axis=0).astype(np.float64)


def _run_ae_deepcopy_only(tr_z: np.ndarray, ev_z: np.ndarray, hp: dict, device: torch.device, seed: int = 42):
    """Official AutoEncoder pipeline (row-MinMax + col-Z, 50 ep) with deepcopy best-state fix isolated."""
    from TSB_AD.models.AE import InnerAutoencoder

    hidden = list(hp.get("hidden_neurons", [128, 64]))
    batch_size = int(hp.get("batch_size", 128))
    max_epochs = int(hp.get("epochs", 50))
    lr = float(hp.get("lr", 1e-3))

    tr_mm, ev_mm = _row_minmax(tr_z), _row_minmax(ev_z)
    mu = np.mean(tr_mm, axis=0)
    sd = np.where(np.std(tr_mm, axis=0) == 0, 1e-8, np.std(tr_mm, axis=0))
    tr_norm = np.ascontiguousarray((tr_mm - mu) / sd, dtype=np.float32)
    ev_norm = np.ascontiguousarray((ev_mm - mu) / sd, dtype=np.float32)

    set_seed(seed)
    model = InnerAutoencoder(
        n_features=int(tr_norm.shape[1]), hidden_neurons=hidden, dropout_rate=0.2, batch_norm=True, hidden_activation="relu"
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.MSELoss()
    dl_tr = DataLoader(TensorDataset(torch.from_numpy(tr_norm)), batch_size=batch_size, shuffle=True, drop_last=True)

    best_loss, best_state = float("inf"), None
    for _ in range(max_epochs):
        model.train()
        losses = []
        for (xb,) in dl_tr:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), xb)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        ep_loss = float(np.mean(losses)) if losses else float("inf")
        if ep_loss <= best_loss:
            best_loss, best_state = ep_loss, copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return _score_pairwise(model, ev_norm, batch_size, device)


def _run_ae_no_row_minmax(tr_z: np.ndarray, ev_z: np.ndarray, hp: dict, device: torch.device, seed: int = 42):
    """Exact TSB_AD InnerAutoencoder trained on column Z-scores only (bypassing internal row-wise MinMax)."""
    from TSB_AD.models.AE import InnerAutoencoder

    hidden = list(hp.get("hidden_neurons", [128, 64]))
    batch_size = int(hp.get("batch_size", 128))
    max_epochs = int(hp.get("epochs", 50))
    lr = float(hp.get("lr", 1e-3))
    d_ch = int(tr_z.shape[1])

    set_seed(seed)
    model = InnerAutoencoder(
        n_features=d_ch, hidden_neurons=hidden, dropout_rate=0.2, batch_norm=True, hidden_activation="relu"
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.MSELoss()
    dl_tr = DataLoader(TensorDataset(torch.from_numpy(np.ascontiguousarray(tr_z, dtype=np.float32))), batch_size=batch_size, shuffle=True, drop_last=True)

    best_loss, best_state = float("inf"), None
    for _ in range(max_epochs):
        model.train()
        losses = []
        for (xb,) in dl_tr:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), xb)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        ep_loss = float(np.mean(losses)) if losses else float("inf")
        if ep_loss <= best_loss:
            best_loss, best_state = ep_loss, copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return _score_pairwise(model, ev_z, batch_size, device)


def _run_ae_early_stopping(tr_z: np.ndarray, ev_z: np.ndarray, hp: dict, device: torch.device, seed: int = 42):
    """Mirror TSB_AD.models.AE pipeline (row-MinMax + col-Z) with chronological 80/20 early stopping (patience=3)."""
    from TSB_AD.models.AE import InnerAutoencoder

    hidden = list(hp.get("hidden_neurons", [128, 64]))
    batch_size = int(hp.get("batch_size", 128))
    max_epochs = int(hp.get("epochs", 50))
    lr = float(hp.get("lr", 1e-3))
    d_ch = int(tr_z.shape[1])

    tr_mm, ev_mm = _row_minmax(tr_z), _row_minmax(ev_z)
    sp = int(0.8 * len(tr_mm))
    tr_part, va_part = tr_mm[:sp], tr_mm[sp:]
    mu = np.mean(tr_part, axis=0)
    sd = np.where(np.std(tr_part, axis=0) == 0, 1e-8, np.std(tr_part, axis=0))

    tr_norm = np.ascontiguousarray((tr_part - mu) / sd, dtype=np.float32)
    va_norm = np.ascontiguousarray((va_part - mu) / sd, dtype=np.float32)
    ev_norm = np.ascontiguousarray((ev_mm - mu) / sd, dtype=np.float32)

    set_seed(seed)
    model = InnerAutoencoder(
        n_features=d_ch, hidden_neurons=hidden, dropout_rate=0.2, batch_norm=True, hidden_activation="relu"
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.MSELoss()
    dl_tr = DataLoader(
        TensorDataset(torch.from_numpy(tr_norm)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(tr_norm) % batch_size == 1),
    )
    dl_va = DataLoader(TensorDataset(torch.from_numpy(va_norm)), batch_size=max(256, batch_size), shuffle=False)

    best_val, best_state, no_imp, patience = float("inf"), None, 0, 3
    for _ in range(max_epochs):
        model.train()
        for (xb,) in dl_tr:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), xb)
            loss.backward()
            opt.step()
        model.eval()
        vsum, vn = 0.0, 0
        with torch.no_grad():
            for (xb,) in dl_va:
                xb = xb.to(device)
                vsum += float(crit(model(xb), xb).item()) * len(xb)
                vn += len(xb)
        vmean = vsum / max(1, vn)
        if vmean < best_val - 1e-8:
            best_val, best_state, no_imp = vmean, copy.deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return _score_pairwise(model, ev_norm, batch_size, device)


def run_ae_mechanism_ablation(records: list, device: torch.device, seed: int = 42) -> dict:
    """Evaluate 6 AutoEncoder scaling/early-stopping variants across the 21 high-collapse series."""
    if run_Semisupervise_AD is None or tsbad_get_metrics is None:
        raise ImportError("TSB-AD is required to execute the AutoEncoder mechanism ablation.")
    hp = dict(Optimal_Multi_algo_HP_dict.get("AutoEncoder", {}))
    out = {}
    for _, fam, _, fname, tr_raw, ev_raw, ev_y in records:
        if fam not in AE_COLLAPSE_FAMILIES:
            continue
        sw = compute_official_sw(ev_raw[:, 0])
        tr_z, ev_z = fit_full_train_zscore(tr_raw, ev_raw)
        rob = RobustScaler().fit(tr_raw)
        tr_rob = np.clip(np.nan_to_num(rob.transform(tr_raw).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
        ev_rob = np.clip(np.nan_to_num(rob.transform(ev_raw).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)

        variants = {}
        for vname, tr_in, ev_in in (
            ("AE_Raw", tr_raw.astype(np.float64), ev_raw.astype(np.float64)),
            ("AE_Z_Unbounded", tr_z, ev_z),
            ("AE_Z_Clip5", np.clip(tr_z, -5.0, 5.0), np.clip(ev_z, -5.0, 5.0)),
            ("AE_RobustScaler", tr_rob, ev_rob),
        ):
            set_seed(seed)
            raw_out = run_Semisupervise_AD("AutoEncoder", tr_in, ev_in, **hp)
            sc = _align_score(raw_out, len(tr_in), len(ev_in))
            variants[vname] = evaluate_metrics(sc, ev_y, tsbad_fn=tsbad_get_metrics, sw=sw)

        sc_dc = _run_ae_deepcopy_only(tr_z, ev_z, hp, device, seed=seed)
        variants["AE_Z_DeepCopyOnly"] = evaluate_metrics(sc_dc, ev_y, tsbad_fn=tsbad_get_metrics, sw=sw)

        sc_norow = _run_ae_no_row_minmax(tr_z, ev_z, hp, device, seed=seed)
        variants["AE_Z_NoRowMinMax"] = evaluate_metrics(sc_norow, ev_y, tsbad_fn=tsbad_get_metrics, sw=sw)

        sc_es = _run_ae_early_stopping(tr_z, ev_z, hp, device, seed=seed)
        variants["AE_Z_EarlyStop"] = evaluate_metrics(sc_es, ev_y, tsbad_fn=tsbad_get_metrics, sw=sw)
        out[fname] = {"family": fam, "D": int(tr_raw.shape[1]), "variants": variants}
    return out


def holm_adjust(p_values: list[float]) -> list[float]:
    arr = np.asarray(p_values, dtype=np.float64)
    m = len(arr)
    order = np.argsort(arr)
    out = np.empty(m, dtype=np.float64)
    prev = 0.0
    for i, idx in enumerate(order):
        val = max(prev, min(1.0, (m - i) * arr[idx]))
        out[idx] = val
        prev = val
    return [float(x) for x in out]


def run_zscore_sweep(datasets: list, models: list[str], seed: int) -> dict:
    if run_Semisupervise_AD is None or tsbad_get_metrics is None:
        raise ImportError("TSB-AD is required to execute Z-score baseline sweeps.")
    out: dict[str, dict] = {m: {str(seed): {}} for m in models}
    for model_name in models:
        hp = dict(Optimal_Multi_algo_HP_dict.get(model_name, {}))
        for _, _, tag, _, tr_raw, ev_raw, ev_y in datasets:
            sw = compute_official_sw(ev_raw[:, 0])
            tr_z, ev_z = fit_full_train_zscore(tr_raw, ev_raw)
            set_seed(seed)
            t0 = time.perf_counter()
            raw_out = run_Semisupervise_AD(model_name, tr_z, ev_z, **hp)
            elapsed = float(time.perf_counter() - t0)
            sc = _align_score(raw_out, len(tr_z), len(ev_z))
            metrics = evaluate_metrics(sc, ev_y, tsbad_fn=tsbad_get_metrics, sw=sw)
            metrics["runtime_sec"] = round(elapsed, 4)
            out[model_name][str(seed)][tag] = metrics
    return out


def main():
    parser = argparse.ArgumentParser(description="Execute TSB-AD-M diagnostic suites (preprocessing, precision, AE mechanism).")
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--manifest", default="./results/balanced_69_manifest.json")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suite", choices=("p20_zscore", "b69_zscore", "ae_mechanism"), required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extract_dir = ensure_tsbad_m(args.work_dir)

    if args.suite == "p20_zscore":
        datasets = select_primary_20(extract_dir)
        payload = {"device": str(device), "seed": args.seed, "block_1b_zscore_p20": run_zscore_sweep(datasets, ZSCORE_P20_MODELS, args.seed)}
        out_path = os.path.join(args.output_dir, "diagnostic_p20_full.json")
    elif args.suite == "b69_zscore":
        datasets = load_balanced_69(extract_dir, args.manifest)
        payload = {"device": str(device), "seed": args.seed, "block_2a_zscore_b69": run_zscore_sweep(datasets, ZSCORE_B69_MODELS, args.seed)}
        out_path = os.path.join(args.output_dir, "diagnostic_b69_full.json")
    else:
        datasets = load_balanced_69(extract_dir, args.manifest)
        payload = {"device": str(device), "seed": args.seed, "block_c_ae_mechanism": run_ae_mechanism_ablation(datasets, device, seed=args.seed)}
        out_path = os.path.join(args.output_dir, "ae_mechanism_ablation.json")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {args.suite} output to {out_path}")


if __name__ == "__main__":
    main()
