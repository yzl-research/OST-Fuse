import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ost_fuse.data import ensure_tsbad_m, fit_full_train_zscore, select_primary_20
from ost_fuse.metrics import compute_official_sw, evaluate_metrics
from ost_fuse.model import set_seed

from TSB_AD.evaluation.metrics import get_metrics as tsbad_get_metrics
from TSB_AD.HP_list import Optimal_Multi_algo_HP_dict
from TSB_AD.model_wrapper import run_Semisupervise_AD, run_Unsupervise_AD

try:
    from pyod.models.pca import PCA as PyOD_PCA
except Exception:
    PyOD_PCA = None


TRANSDUCTIVE_ALGOS = {"PCA", "IForest", "KNN", "RobustPCA"}
ZSCORE_CONTROLS = {"CNN_ZScore": "CNN", "LSTMAD_ZScore": "LSTMAD"}


def run_tsbad_detector(
    name: str,
    train_raw: np.ndarray,
    eval_raw: np.ndarray,
    seed: int = 42,
):
    n_ch = train_raw.shape[1]
    n_comp = max(1, min(n_ch - 1, int(n_ch * 0.25))) if n_ch > 1 else 1
    set_seed(seed)

    if name == "PCA_Inductive":
        if PyOD_PCA is None:
            raise ImportError("pyod is required for PCA_Inductive.")
        tr_z, ev_z = fit_full_train_zscore(train_raw, eval_raw)
        clf = PyOD_PCA(n_components=n_comp)
        clf.fit(tr_z)
        return np.nan_to_num(
            np.asarray(clf.decision_function(ev_z), dtype=np.float64), nan=0.0
        )

    if name == "CATCH":
        try:
            from CATCH import CATCH as CATCHModel  # noqa: F401
        except Exception as exc:
            raise ImportError(
                "Official CATCH repository is required to run the CATCH baseline "
                "(https://github.com/decisionintelligence/CATCH)."
            ) from exc
        tr_z, ev_z = fit_full_train_zscore(train_raw, eval_raw)
        hp = dict(Optimal_Multi_algo_HP_dict.get("CATCH", {}))
        score = run_Semisupervise_AD("CATCH", tr_z, ev_z, **hp)
        return np.nan_to_num(np.asarray(score, dtype=np.float64).reshape(-1), nan=0.0)

    if name in ZSCORE_CONTROLS or name.endswith("_ZScore"):
        base_name = ZSCORE_CONTROLS.get(name, name[:-7])
        tr_z, ev_z = fit_full_train_zscore(train_raw, eval_raw)
        hp = dict(Optimal_Multi_algo_HP_dict.get(base_name, {}))
        score = run_Semisupervise_AD(base_name, tr_z, ev_z, **hp)
        return np.nan_to_num(np.asarray(score, dtype=np.float64).reshape(-1), nan=0.0)

    hp = dict(Optimal_Multi_algo_HP_dict.get(name, {}))
    if name in TRANSDUCTIVE_ALGOS:
        score = run_Unsupervise_AD(name, eval_raw.astype(np.float64), **hp)
    else:
        # All official semi-supervised TSB-AD baselines receive 100% of train_raw verbatim.
        score = run_Semisupervise_AD(
            name, train_raw.astype(np.float64), eval_raw.astype(np.float64), **hp
        )
    return np.nan_to_num(np.asarray(score, dtype=np.float64).reshape(-1), nan=0.0)


def main():
    parser = argparse.ArgumentParser(
        description="Run official TSB-AD baselines, Z-score controls, and integer-rank PyOD PCA_Inductive on primary 20 series."
    )
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "PCA",
            "PCA_Inductive",
            "RobustPCA",
            "IForest",
            "KNN",
            "AutoEncoder",
            "CNN",
            "LSTMAD",
            "CNN_ZScore",
            "LSTMAD_ZScore",
            "USAD",
            "OmniAnomaly",
            "TranAD",
            "FITS",
            "TimesNet",
            "AnomalyTransformer",
        ],
    )
    parser.add_argument(
        "--zscore-controls",
        nargs="*",
        default=[],
        help="Additional deep baseline names to evaluate with train-only Z-score (e.g. AutoEncoder USAD TranAD FITS TimesNet OmniAnomaly).",
    )
    parser.add_argument(
        "--include-catch",
        action="store_true",
        help="Include the official CATCH baseline when installed in the Python environment.",
    )
    args = parser.parse_args()
    for extra_m in args.zscore_controls:
        ctrl_name = extra_m if extra_m.endswith("_ZScore") else f"{extra_m}_ZScore"
        if ctrl_name not in args.models:
            args.models.append(ctrl_name)
    if args.include_catch and "CATCH" not in args.models:
        args.models.append("CATCH")

    extract_dir = ensure_tsbad_m(args.work_dir)
    datasets = select_primary_20(extract_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = []
    for split_group, fam, tag, fname, train_raw, eval_raw, eval_y in datasets:
        sw = compute_official_sw(train_raw)
        for model_name in args.models:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            score = run_tsbad_detector(model_name, train_raw, eval_raw, seed=args.seed)
            runtime = float(time.perf_counter() - t0)
            vram = (
                float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                if device.type == "cuda" and model_name not in TRANSDUCTIVE_ALGOS and model_name != "PCA_Inductive"
                else 0.0
            )
            metrics = evaluate_metrics(score, eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
            records.append(
                {
                    "model": model_name,
                    "seed": args.seed,
                    "split": split_group,
                    "family": fam,
                    "tag": tag,
                    "filename": fname,
                    "sliding_window": sw,
                    "runtime_sec": runtime,
                    "peak_vram_mb": vram,
                    "metrics": metrics,
                }
            )
            print(
                f"[{model_name:18s}] {tag:14s} VUS-PR={metrics['vus_pr']:.4f} "
                f"VUS-ROC={metrics['vus_roc']:.4f} ({runtime:.2f}s)"
            )

    out_path = os.path.join(args.output_dir, "primary_20_baselines_run.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"records": records}, f, indent=2)
    print(f"Saved {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()
