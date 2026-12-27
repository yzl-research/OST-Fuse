"""Audit official TSB-AD v1.5 wrappers, model parameter counts, and 200-file signal duplicates.

Reproduces results/wrapper_audit_and_dedup200.json against an extracted TSB-AD-M directory.
"""

import argparse
import hashlib
import importlib.metadata as md
import inspect
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ost_fuse.data import ensure_tsbad_m, parse_tsbad_filename
from ost_fuse.model import OSTFuse

AUDIT_BASELINES = [
    "PCA", "IForest", "KNN", "RobustPCA",
    "AutoEncoder", "CNN", "LSTMAD", "USAD", "OmniAnomaly",
    "TranAD", "FITS", "TimesNet", "AnomalyTransformer",
]

MODULE_NAME_MAP = {"AutoEncoder": "AE"}

REP_DIMS = [
    ("Exathlon_2_D8", 8),
    ("SMAP_D25", 25),
    ("SMD_D38", 38),
    ("MSL_D55", 55),
    ("SWaT_D66", 66),
]

SCALING_TOKENS = (
    "StandardScaler", "MinMaxScaler", "RobustScaler", "mean(", "std(",
    "patience", "EarlyStopping", "autocast", "validation_size", "val_split", "early_stop",
)


def column_hashes(x_mat: np.ndarray) -> set[str]:
    hashes: set[str] = set()
    x64 = np.asarray(x_mat, dtype=np.float64)
    for col in range(x64.shape[1]):
        hashes.add(hashlib.sha1(np.round(x64[:, col], 6).tobytes()).hexdigest())
    return hashes


def series_regime_stats(train_raw: np.ndarray, eval_raw: np.ndarray) -> dict:
    tr = train_raw.astype(np.float64)
    ev = eval_raw.astype(np.float64)
    tr_std = np.std(tr, axis=0)
    tr_mean = np.mean(tr, axis=0)
    ev_mean = np.mean(ev, axis=0)
    nz_std = tr_std[tr_std > 1e-8]
    if len(nz_std) == 0:
        scale_ratio = 1.0
    else:
        scale_ratio = float(np.max(tr_std) / max(float(np.min(nz_std)), 1e-6))
    valid = tr_std > 1e-6
    if valid.any():
        tt_shift_med = float(np.median(np.abs(ev_mean[valid] - tr_mean[valid]) / tr_std[valid]))
        ev_z = (ev[:, valid] - tr_mean[valid]) / tr_std[valid]
        m4 = np.mean(ev_z ** 4, axis=0)
        m2 = np.maximum(np.mean(ev_z ** 2, axis=0), 1e-12)
        kurt_med = float(np.median(m4 / (m2 ** 2) - 3.0))
    else:
        tt_shift_med = 0.0
        kurt_med = 0.0
    return {
        "raw_max_abs": float(np.max(np.abs(np.concatenate([tr, ev], axis=0)))),
        "channel_std_min": float(np.min(tr_std)),
        "channel_std_max": float(np.max(tr_std)),
        "channel_scale_ratio": scale_ratio,
        "train_test_mean_shift_med": tt_shift_med,
        "eval_excess_kurt_med": kurt_med,
    }


def audit_wrappers_and_params() -> dict:
    import TSB_AD.model_wrapper as mw
    from TSB_AD.HP_list import Optimal_Multi_algo_HP_dict

    wrappers = {}
    for name in AUDIT_BASELINES:
        fn_name = f"run_{name}"
        fn = getattr(mw, fn_name, None)
        if fn is None:
            wrappers[name] = {"missing": True}
            continue
        wsrc = inspect.getsource(fn)
        pool = "unsup" if name in ("PCA", "IForest", "KNN", "RobustPCA") else "semi"
        mod_short = MODULE_NAME_MAP.get(name, name)
        entry = {
            "pool": pool,
            "default_hp": {
                k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v))
                for k, v in Optimal_Multi_algo_HP_dict.get(name, {}).items()
            },
            "wrapper_uses_scaler": any(tok in wsrc for tok in ("StandardScaler", "MinMaxScaler", "RobustScaler")),
            "wrapper_source": wsrc,
        }
        try:
            mod = __import__(f"TSB_AD.models.{mod_short}", fromlist=[mod_short])
            msrc = inspect.getsource(mod)
            entry["model_module"] = {
                "file": f"<site-packages>/TSB_AD/models/{mod_short}.py",
                "mentions_StandardScaler": "StandardScaler" in msrc,
                "mentions_MinMaxScaler": "MinMaxScaler" in msrc,
                "mentions_RobustScaler": "RobustScaler" in msrc,
                "mentions_EarlyStopping": ("EarlyStopping" in msrc or "early_stop" in msrc),
                "mentions_amp_autocast": "autocast" in msrc,
                "mentions_train_val_split": ("train_val" in msrc or "validation_size" in msrc),
                "mentions_patience": "patience" in msrc,
                "source_excerpt_len": len(msrc),
                "scaling_lines": [ln.strip() for ln in msrc.splitlines() if any(t in ln for t in SCALING_TOKENS)][:30],
            }
        except Exception as exc:
            entry["model_module"] = {"import_err": f"{type(exc).__name__}: {exc}"}
        wrappers[name] = entry

    baselines_by_d: dict[str, dict] = {}
    for label, d_ch in REP_DIMS:
        baselines_by_d[label] = {}
        for name in ("AutoEncoder", "CNN", "LSTMAD", "USAD", "OmniAnomaly", "TranAD", "FITS", "TimesNet", "AnomalyTransformer"):
            mod_short = MODULE_NAME_MAP.get(name, name)
            try:
                mod = __import__(f"TSB_AD.models.{mod_short}", fromlist=[mod_short])
                cls = getattr(mod, name)
                hp = dict(Optimal_Multi_algo_HP_dict.get(name, {}))
                sig = inspect.signature(cls.__init__)
                kw = {k: v for k, v in hp.items() if k in sig.parameters}
                if "input_c" in sig.parameters:
                    kw["input_c"] = d_ch
                if "feats" in sig.parameters:
                    kw["feats"] = d_ch
                if "device" in sig.parameters:
                    kw["device"] = "cpu"
                det = cls(**kw)
                net = getattr(det, "model", None)
                if isinstance(net, nn.Module):
                    baselines_by_d[label][name] = {
                        "class": type(net).__name__,
                        "params": int(sum(p.numel() for p in net.parameters())),
                    }
            except Exception as exc:
                baselines_by_d[label][name] = {"err": f"{type(exc).__name__}: {exc}"}

    ost_by_d = {}
    for label, d_ch in REP_DIMS:
        model = OSTFuse(window_size=100, num_channels=d_ch)
        stored = int(sum(p.numel() for p in model.parameters()))
        rank = int(model.subspace.rank)
        eff = stored - (rank * (rank + 1)) // 2
        ost_by_d[label] = {"D": d_ch, "r": rank, "stored_params": stored, "effective_dof": eff, "q0_buffer_elems": d_ch * d_ch}

    return {
        "tsbad_version": md.version("TSB-AD"),
        "wrappers": wrappers,
        "param_counts": {"baselines_by_D": baselines_by_d, "OST_Fuse_by_D": ost_by_d},
    }


def audit_dedup_200(extract_dir: str, manifest_path: Path | None) -> dict:
    files = []
    for base, _, names in os.walk(extract_dir):
        for fname in sorted(names):
            if fname.endswith(".csv"):
                files.append((fname, os.path.join(base, fname)))

    b69_set = set()
    if manifest_path is not None and manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        b69_set = {e["filename"] for e in man["entries"]}

    exclusions = []
    valid = []
    meta_seen: dict[tuple, str] = {}
    meta_twins = []
    by_shape: dict[tuple, list[dict]] = defaultdict(list)
    by_fam: dict[str, list[dict]] = defaultdict(list)
    regime_b69 = {}

    for fname, fpath in files:
        parsed = parse_tsbad_filename(fname)
        if not parsed:
            exclusions.append({"filename": fname, "reason": "unparsed_filename"})
            continue
        fam, split_idx = parsed
        try:
            arr = pd.read_csv(fpath).dropna().values.astype(np.float32)
        except Exception as exc:
            exclusions.append({"filename": fname, "reason": f"read_error:{type(exc).__name__}"})
            continue
        if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) <= split_idx:
            exclusions.append({"filename": fname, "reason": "invalid_shape"})
            continue
        x_all, y_all = arr[:, :-1], (arr[:, -1] > 0).astype(np.int32)
        n_tr = int(split_idx)
        n_te = int(len(arr) - split_idx)
        anom_ratio = float(y_all[split_idx:].mean())
        m_first = re.search(r"_1st_(\d+)\.csv$", fname)
        first_anom = int(m_first.group(1)) if m_first else -1
        meta_key = (fam, n_tr, n_te, first_anom)
        if meta_key in meta_seen:
            meta_twins.append({"family": fam, "kept": meta_seen[meta_key], "dup": fname})
        else:
            meta_seen[meta_key] = fname
        rec = {
            "family": fam, "filename": fname, "D": int(x_all.shape[1]),
            "n_tr": n_tr, "n_te": n_te, "anom_ratio": anom_ratio, "first_anom": first_anom,
            "col_hashes": column_hashes(x_all),
        }
        valid.append(rec)
        by_shape[(fam, n_tr, n_te)].append(rec)
        by_fam[fam].append(rec)
        if fname in b69_set:
            regime_b69[fname] = {"family": fam, "D": int(x_all.shape[1]), "n_tr": n_tr, "n_te": n_te, **series_regime_stats(x_all[:split_idx], x_all[split_idx:])}

    signal_twins = []
    for (fam, n_tr, n_te), group in by_shape.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                shared = len(a["col_hashes"] & b["col_hashes"])
                if shared > 0:
                    signal_twins.append({
                        "family": fam, "n_tr": n_tr, "n_te": n_te,
                        "f1": a["filename"], "D1": a["D"], "anom1": round(a["anom_ratio"], 4), "1st1": a["first_anom"],
                        "f2": b["filename"], "D2": b["D"], "anom2": round(b["anom_ratio"], 4), "1st2": b["first_anom"],
                        "shared_col_fps": shared,
                    })

    return {
        "total_csv_files": len(files),
        "valid_csv_count": len(valid),
        "exclusion_count": len(exclusions),
        "exclusions": exclusions,
        "meta_twin_count": len(meta_twins),
        "meta_twins": meta_twins,
        "signal_twins_all200_count": len(signal_twins),
        "signal_twins_all200": signal_twins,
        "regime_b69": regime_b69,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit TSB-AD v1.5 wrappers, parameter counts, and 200-file signal duplicates.")
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--manifest", default="./results/balanced_69_manifest.json")
    parser.add_argument("--output", default="./results/wrapper_audit_and_dedup200.json")
    args = parser.parse_args()

    extract_dir = ensure_tsbad_m(args.work_dir)
    payload = {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "block_1a_audit": audit_wrappers_and_params(),
        "block_1e_dedup200": audit_dedup_200(extract_dir, Path(args.manifest)),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote audit and deduplication report to {args.output}")


if __name__ == "__main__":
    main()
