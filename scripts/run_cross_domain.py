import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ost_fuse.data import ensure_tsbad_m, load_cross_11, prepare_chronological_splits
from ost_fuse.metrics import compute_official_sw, evaluate_metrics
from ost_fuse.model import OSTConfig
from scripts.run_baselines import run_tsbad_detector
from scripts.run_benchmark import score_ost_fuse

try:
    from TSB_AD.evaluation.metrics import get_metrics as tsbad_get_metrics
except Exception:
    tsbad_get_metrics = None


def main():
    parser = argparse.ArgumentParser(
        description="Run OST-Fuse and official TSB-AD baselines across 11 unseen TSB-AD-M domains."
    )
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["PCA", "PCA_Inductive", "IForest", "KNN", "AutoEncoder", "CNN", "LSTMAD"],
    )
    args = parser.parse_args()

    extract_dir = ensure_tsbad_m(args.work_dir)
    records_ds = load_cross_11(extract_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []
    for split_group, fam, tag, fname, train_raw, eval_raw, eval_y in records_ds:
        _, _, tr_norm, hold_norm, eval_norm = prepare_chronological_splits(train_raw, eval_raw)
        sw = compute_official_sw(train_raw)

        cfg = OSTConfig(seed=args.seed)
        out = score_ost_fuse(tr_norm, hold_norm, eval_norm, cfg, device)
        metrics = evaluate_metrics(out["score"], eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
        results.append(
            {
                "model": "OST-Fuse",
                "seed": args.seed,
                "split": split_group,
                "family": fam,
                "tag": tag,
                "filename": fname,
                "n_channels": int(tr_norm.shape[1]),
                "sliding_window": sw,
                "runtime_sec": out["runtime_sec"],
                "metrics": metrics,
            }
        )
        print(
            f"[Cross-11][OST-Fuse] {fam:12s} D={tr_norm.shape[1]:3d} "
            f"VUS-PR={metrics['vus_pr']:.4f} VUS-ROC={metrics['vus_roc']:.4f}"
        )

        for bname in args.baselines:
            score = run_tsbad_detector(
                bname, train_raw, eval_raw, tr_norm, eval_norm, seed=args.seed
            )
            bm = evaluate_metrics(score, eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
            results.append(
                {
                    "model": bname,
                    "seed": args.seed,
                    "split": split_group,
                    "family": fam,
                    "tag": tag,
                    "filename": fname,
                    "n_channels": int(tr_norm.shape[1]),
                    "sliding_window": sw,
                    "metrics": bm,
                }
            )
            print(
                f"[Cross-11][{bname:14s}] {fam:12s} "
                f"VUS-PR={bm['vus_pr']:.4f} VUS-ROC={bm['vus_roc']:.4f}"
            )

    out_path = os.path.join(args.output_dir, "cross_domain_run.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"records": results}, f, indent=2)
    print(f"Saved {len(results)} Cross-11 records to {out_path}")


if __name__ == "__main__":
    main()
