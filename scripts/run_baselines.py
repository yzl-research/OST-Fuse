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

from ost_fuse.data import ensure_tsbad_m, prepare_chronological_splits, select_primary_20
from ost_fuse.metrics import evaluate_metrics
from ost_fuse.model import set_seed

from TSB_AD.evaluation.metrics import get_metrics as tsbad_get_metrics
from TSB_AD.models.AutoEncoder import AutoEncoder
from TSB_AD.models.CNN import CNN
from TSB_AD.models.FITS import FITS
from TSB_AD.models.IForest import IForest
from TSB_AD.models.KNN import KNN
from TSB_AD.models.LSTMAD import LSTMAD
from TSB_AD.models.OmniAnomaly import OmniAnomaly
from TSB_AD.models.PCA import PCA
from TSB_AD.models.RobustPCA import RobustPCA
from TSB_AD.models.TimesNet import TimesNet
from TSB_AD.models.TranAD import TranAD
from TSB_AD.models.USAD import USAD
from TSB_AD.models.AnomalyTransformer import AnomalyTransformer

try:
    from pyod.models.pca import PCA as PyOD_PCA
except Exception:
    PyOD_PCA = None


def run_tsbad_detector(name: str, tr_norm: np.ndarray, eval_norm: np.ndarray):
    n_ch = tr_norm.shape[1]
    n_comp = max(1, min(n_ch - 1, int(n_ch * 0.25))) if n_ch > 1 else 1
    set_seed(42)

    if name == "PCA_Inductive":
        if PyOD_PCA is None:
            raise ImportError("pyod is required for PCA_Inductive.")
        clf = PyOD_PCA(n_components=n_comp)
        clf.fit(tr_norm)
        return np.nan_to_num(np.asarray(clf.decision_function(eval_norm), dtype=np.float64), nan=0.0)

    if name == "PCA":
        clf = PCA(n_components=n_comp)
        clf.fit(eval_norm)
        return np.asarray(clf.decision_scores_, dtype=np.float64)

    if name == "RobustPCA":
        clf = RobustPCA(max_iter=100)
        clf.fit(eval_norm)
        return np.asarray(clf.decision_scores_, dtype=np.float64)

    if name == "IForest":
        clf = IForest(n_estimators=200)
        clf.fit(tr_norm)
        return np.asarray(clf.decision_function(eval_norm), dtype=np.float64)

    if name == "KNN":
        clf = KNN(n_neighbors=5, method="largest")
        clf.fit(tr_norm)
        return np.asarray(clf.decision_function(eval_norm), dtype=np.float64)

    builders = {
        "AutoEncoder": lambda: AutoEncoder(batch_size=128, epochs=25, lr=1e-3, hidden_neurons=[max(32, n_ch), 16, 16, max(32, n_ch)]),
        "CNN": lambda: CNN(window_size=100, batch_size=128, epochs=25, lr=1e-3, num_channel=[32, 32, 40]),
        "LSTMAD": lambda: LSTMAD(window_size=100, lr=1e-3, epochs=25, batch_size=128),
        "USAD": lambda: USAD(win_size=100, batch_size=128, epochs=25, lr=1e-3),
        "OmniAnomaly": lambda: OmniAnomaly(win_size=100, batch_size=128, epochs=25, lr=1e-3),
        "TranAD": lambda: TranAD(win_size=10, batch_size=128, epochs=25, lr=1e-3),
        "FITS": lambda: FITS(win_size=100, batch_size=128, epochs=25, lr=1e-3),
        "TimesNet": lambda: TimesNet(win_size=96, batch_size=128, epochs=25, lr=1e-3),
        "AnomalyTransformer": lambda: AnomalyTransformer(win_size=100, batch_size=128, epochs=25, lr=1e-3),
    }
    clf = builders[name]()
    clf.fit(tr_norm)
    return np.asarray(clf.decision_function(eval_norm), dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="Run TSB-AD baseline suite on primary 20 series.")
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--output-dir", default="./results")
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
            "USAD",
            "OmniAnomaly",
            "TranAD",
            "FITS",
            "TimesNet",
            "AnomalyTransformer",
        ],
    )
    args = parser.parse_args()

    extract_dir = ensure_tsbad_m(args.work_dir)
    datasets = select_primary_20(extract_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = []
    for split_group, fam, tag, fname, train_raw, eval_raw, eval_y in datasets:
        _, _, tr_norm, _, eval_norm = prepare_chronological_splits(train_raw, eval_raw)
        for model_name in args.models:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            score = run_tsbad_detector(model_name, tr_norm, eval_norm)
            runtime = float(time.perf_counter() - t0)
            vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
            metrics = evaluate_metrics(score, eval_y, tsbad_fn=tsbad_get_metrics)
            records.append(
                {
                    "model": model_name,
                    "split": split_group,
                    "family": fam,
                    "tag": tag,
                    "filename": fname,
                    "runtime_sec": runtime,
                    "peak_vram_mb": vram,
                    "metrics": metrics,
                }
            )
            print(f"[{model_name:18s}] {tag:14s} VUS-PR={metrics['vus_pr']:.4f} VUS-ROC={metrics['vus_roc']:.4f}")

    out_path = os.path.join(args.output_dir, "primary_20_baselines_run.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"records": records}, f, indent=2)
    print(f"Saved {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()
