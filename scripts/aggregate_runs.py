"""Aggregate flat {"records": [...]} outputs from run_*.py into nested summary JSONs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def aggregate_primary20(records: list[dict]) -> dict:
    datasets: dict = {}
    for rec in records:
        if rec.get("model") != "OST-Fuse":
            continue
        tag = rec["tag"]
        seed = str(rec["seed"])
        ds = datasets.setdefault(
            tag,
            {
                "split_group": rec["split"],
                "family": rec["family"],
                "filename": rec["filename"],
                "num_channels": rec["n_channels"],
                "sliding_window": rec["sliding_window"],
                "seed_runs": {},
            },
        )
        m = rec["metrics"]
        ds["seed_runs"][seed] = {
            **m,
            "params": rec.get("n_params"),
            "train_sec": rec.get("train_sec"),
            "infer_sec": rec.get("infer_sec"),
            "total_sec": rec.get("runtime_sec"),
            "peak_vram_mb": rec.get("peak_vram_mb"),
            "sin_theta_fro": rec.get("sin_theta_fro"),
        }
    return {"datasets": datasets}


def aggregate_sensitivity(records: list[dict]) -> dict:
    datasets: dict = {}
    for rec in records:
        tag = rec["tag"]
        ds = datasets.setdefault(
            tag,
            {
                "split_group": rec["split"],
                "family": rec["family"],
                "filename": rec["filename"],
                "sliding_window": rec["sliding_window"],
                "sweeps": {},
            },
        )
        ds["sweeps"][rec["config"]] = rec["metrics"]
    return {"datasets": datasets}


def aggregate_balanced69(records: list[dict]) -> dict:
    by_model: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    fam_by_file: dict[str, str] = {}
    for rec in records:
        m = rec["model"]
        fn = rec["filename"]
        fam_by_file[fn] = rec["family"]
        by_model[m][fn].append(rec["metrics"])

    overall, fammacro = {}, {}
    for m, file_map in by_model.items():
        per_file_pr = {fn: float(np.mean([x["vus_pr"] for x in xs])) for fn, xs in file_map.items()}
        per_file_roc = {fn: float(np.mean([x["vus_roc"] for x in xs])) for fn, xs in file_map.items()}
        per_file_ap = {fn: float(np.mean([x["auc_pr"] for x in xs])) for fn, xs in file_map.items()}
        per_file_f1 = {fn: float(np.mean([x["standard_f1"] for x in xs])) for fn, xs in file_map.items()}
        overall[m] = {
            "n_ok": len(file_map),
            "vus_pr": float(np.mean(list(per_file_pr.values()))),
            "vus_roc": float(np.mean(list(per_file_roc.values()))),
            "auc_pr": float(np.mean(list(per_file_ap.values()))),
            "standard_f1": float(np.mean(list(per_file_f1.values()))),
        }
        fam_pr: dict[str, list[float]] = defaultdict(list)
        fam_roc: dict[str, list[float]] = defaultdict(list)
        for fn in file_map:
            fam_pr[fam_by_file[fn]].append(per_file_pr[fn])
            fam_roc[fam_by_file[fn]].append(per_file_roc[fn])
        fammacro[m] = {
            "vus_pr": float(np.mean([np.mean(v) for v in fam_pr.values()])),
            "vus_roc": float(np.mean([np.mean(v) for v in fam_roc.values()])),
        }
    return {"n_datasets": len(fam_by_file), "overall": overall, "fammacro17": fammacro}


def main():
    parser = argparse.ArgumentParser(
        description="Convert flat *_run.json outputs from run_*.py into nested summary JSONs."
    )
    parser.add_argument("--input-dir", default="./results", help="Directory containing *_run.json files.")
    parser.add_argument("--output-dir", default="./results_aggregated", help="Destination directory.")
    parser.add_argument(
        "--build-summaries",
        action="store_true",
        help="Rebuild final_stats.json and summary_tables.json cross-check summaries from existing nested JSON logs.",
    )
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    p20_path = in_dir / "primary_20_ost_fuse_run.json"
    if p20_path.exists():
        data = json.loads(p20_path.read_text(encoding="utf-8"))
        out = aggregate_primary20(data["records"])
        (out_dir / "primary_20_ost_fuse.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        written.append("primary_20_ost_fuse.json")

    sens_path = in_dir / "sensitivity_280_run.json"
    if sens_path.exists():
        data = json.loads(sens_path.read_text(encoding="utf-8"))
        out = aggregate_sensitivity(data["records"])
        (out_dir / "sensitivity_280.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        written.append("sensitivity_280.json")

    b69_path = in_dir / "balanced_69_run.json"
    if b69_path.exists():
        data = json.loads(b69_path.read_text(encoding="utf-8"))
        out = aggregate_balanced69(data["records"])
        (out_dir / "balanced_69_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        written.append("balanced_69_summary.json")

    if args.build_summaries:
        src_p20 = in_dir / "primary_20_ost_fuse.json"
        src_b69 = in_dir / "balanced_69_summary.json"
        if src_p20.exists():
            p20_data = json.loads(src_p20.read_text(encoding="utf-8"))
            ost_s42_vals = [
                ds["seed_runs"]["42"]["vus_pr"]
                for ds in p20_data["datasets"].values()
            ]
            rebuilt = {
                "primary20_ost_s42_vus_pr": float(np.mean(ost_s42_vals)),
                "primary20_n_series": len(ost_s42_vals),
            }
            if src_b69.exists():
                b69_data = json.loads(src_b69.read_text(encoding="utf-8"))
                rebuilt["balanced69_n_series"] = b69_data.get("n_datasets")
                if "uniform_s42" in b69_data:
                    rebuilt["balanced69_ost_s42_vus_pr"] = b69_data["uniform_s42"]["ost_overall"]["vus_pr"]
            (out_dir / "rebuilt_summary_manifest.json").write_text(json.dumps(rebuilt, indent=2), encoding="utf-8")
            written.append("rebuilt_summary_manifest.json")

    print(f"Aggregated {len(written)} file(s) into {out_dir}: {written}")


if __name__ == "__main__":
    main()
