import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ost_fuse.data import ensure_tsbad_m, prepare_chronological_splits, select_primary_20
from ost_fuse.metrics import compute_official_sw, evaluate_metrics
from ost_fuse.model import OSTConfig
from scripts.run_benchmark import score_ost_fuse

try:
    from TSB_AD.evaluation.metrics import get_metrics as tsbad_get_metrics
except Exception:
    tsbad_get_metrics = None


SWEEP_CONFIGS = [
    ("default_r0.25_L100_d64", dict(rank_ratio=0.25, window_size=100, d_model=64, nu=1.0)),
    ("nu_0.5", dict(nu=0.5)),
    ("nu_1.0", dict(nu=1.0)),
    ("nu_2.0", dict(nu=2.0)),
    ("nu_5.0", dict(nu=5.0)),
    ("nu_inf_Gaussian", dict(nu=float("inf"))),
    ("rank_0.10", dict(rank_ratio=0.10)),
    ("rank_0.50", dict(rank_ratio=0.50)),
    ("rank_0.75", dict(rank_ratio=0.75)),
    ("win_50", dict(window_size=50)),
    ("win_150", dict(window_size=150)),
    ("win_200", dict(window_size=200)),
    ("dmodel_32", dict(d_model=32)),
    ("dmodel_128", dict(d_model=128)),
]


def main():
    parser = argparse.ArgumentParser(
        description="Run 14-configuration x 20-series hyperparameter sensitivity sweep."
    )
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--output-dir", default="./results")
    args = parser.parse_args()

    extract_dir = ensure_tsbad_m(args.work_dir)
    datasets = select_primary_20(extract_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = []
    for cfg_name, overrides in SWEEP_CONFIGS:
        nu = float(overrides.get("nu", 1.0))
        cfg = OSTConfig(
            seed=42,
            rank_ratio=float(overrides.get("rank_ratio", 0.25)),
            window_size=int(overrides.get("window_size", 100)),
            d_model=int(overrides.get("d_model", 64)),
        )
        vus_prs = []
        for split_group, fam, tag, fname, train_raw, eval_raw, eval_y in datasets:
            _, _, tr_norm, hold_norm, eval_norm = prepare_chronological_splits(train_raw, eval_raw)
            sw = compute_official_sw(train_raw)
            out = score_ost_fuse(tr_norm, hold_norm, eval_norm, cfg, device, nu=nu)
            metrics = evaluate_metrics(out["score"], eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
            vus_prs.append(metrics["vus_pr"])
            records.append(
                {
                    "config": cfg_name,
                    "split": split_group,
                    "family": fam,
                    "tag": tag,
                    "filename": fname,
                    "sliding_window": sw,
                    "metrics": metrics,
                }
            )
        print(f"[Sensitivity {cfg_name:24s}] Mean VUS-PR={sum(vus_prs) / len(vus_prs):.4f}")

    out_path = os.path.join(args.output_dir, "sensitivity_280_run.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"records": records}, f, indent=2)
    print(f"Saved {len(records)} sensitivity records to {out_path}")


if __name__ == "__main__":
    main()
