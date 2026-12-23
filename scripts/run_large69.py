import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ost_fuse.data import ensure_tsbad_m, load_balanced_69, prepare_chronological_splits
from ost_fuse.metrics import compute_official_sw, evaluate_metrics
from ost_fuse.model import OSTConfig
from scripts.run_baselines import TRANSDUCTIVE_ALGOS, run_tsbad_detector
from scripts.run_benchmark import score_ost_fuse

try:
    from TSB_AD.evaluation.metrics import get_metrics as tsbad_get_metrics
except Exception:
    tsbad_get_metrics = None


def _classical_worker(name: str, eval_raw: np.ndarray, out_q: mp.Queue):
    try:
        from TSB_AD.HP_list import Optimal_Multi_algo_HP_dict
        from TSB_AD.model_wrapper import run_Unsupervise_AD

        t0 = time.perf_counter()
        hp = dict(Optimal_Multi_algo_HP_dict.get(name, {}))
        score = np.nan_to_num(
            np.asarray(run_Unsupervise_AD(name, eval_raw, **hp), dtype=np.float64).reshape(-1),
            nan=0.0,
        )
        out_q.put(("ok", score, float(time.perf_counter() - t0)))
    except Exception as exc:
        out_q.put(("error", str(exc), 0.0))


def _run_classical_with_timeout(name: str, eval_raw: np.ndarray, timeout_sec: int = 180):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_classical_worker, args=(name, eval_raw, q))
    proc.start()
    proc.join(timeout_sec)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(2)
        return ("timeout", None, float(timeout_sec))
    if not q.empty():
        return q.get()
    return ("error", "empty_queue", 0.0)


def _eval_metrics_task(args):
    score, eval_y, sw = args
    from TSB_AD.evaluation.metrics import get_metrics

    return evaluate_metrics(score, eval_y, tsbad_fn=get_metrics, sw=sw)


def main():
    parser = argparse.ArgumentParser(
        description="Run Balanced-69 (all 17 TSB-AD-M domains) evaluation with timeout protection."
    )
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--manifest", default="./results/balanced_69_manifest.json")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
        help="Random seeds applied symmetrically to all models (default: [42]).",
    )
    parser.add_argument(
        "--ost-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional separate seed list for OST-Fuse dispersion reporting.",
    )
    parser.add_argument(
        "--run-ablations",
        action="store_true",
        help="Run all Table 7 Balanced-69 ablation variants (UnprojTemporal, TemporalOnly, GaussianRMS, UnprojFusion, FrozenU0, NoStopGrad, ForcedRank1, SubspaceOnly).",
    )
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--metric-workers", type=int, default=4)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "OST_Fuse",
            "PCA_Inductive",
            "AutoEncoder",
            "CNN",
            "LSTMAD",
            "CNN_ZScore",
            "LSTMAD_ZScore",
            "USAD",
            "OmniAnomaly",
            "TranAD",
            "FITS",
            "PCA",
            "IForest",
            "KNN",
        ],
    )
    args = parser.parse_args()

    extract_dir = ensure_tsbad_m(args.work_dir)
    datasets = load_balanced_69(extract_dir, args.manifest)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metric_pool = (
        ProcessPoolExecutor(max_workers=args.metric_workers, mp_context=mp.get_context("spawn"))
        if tsbad_get_metrics is not None and args.metric_workers > 1
        else None
    )

    records = []
    try:
        for idx, (_, fam, tag, fname, train_raw, eval_raw, eval_y) in enumerate(datasets, 1):
            _, _, tr_norm, hold_norm, eval_norm = prepare_chronological_splits(train_raw, eval_raw)
            sw = compute_official_sw(train_raw)
            pending = []

            for m in args.models:
                if m == "OST_Fuse":
                    ost_seeds = args.ost_seeds if args.ost_seeds else args.seeds
                    for seed in ost_seeds:
                        cfg = OSTConfig(seed=seed)
                        out = score_ost_fuse(tr_norm, hold_norm, eval_norm, cfg, device)
                        if metric_pool is not None:
                            fut = metric_pool.submit(_eval_metrics_task, (out["score"], eval_y, sw))
                        else:
                            fut = evaluate_metrics(out["score"], eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
                        pending.append((m, seed, out["runtime_sec"], out["peak_vram_mb"], "ok", fut))
                    if args.run_ablations:
                        b69_ablations = [
                            ("ab_UnprojTemporal", dict(project_temporal=False), "temporal", 1.0, False),
                            ("ab_TemporalOnly", dict(), "temporal", 1.0, True),
                            ("ab_GaussianRMS", dict(), "fused", float("inf"), True),
                            ("ab_UnprojFusion", dict(project_temporal=False), "fused", 1.0, False),
                            ("ab_FrozenU0", dict(trainable_u=False), "fused", 1.0, True),
                            ("ab_NoStopGrad", dict(stop_grad_u=False), "fused", 1.0, True),
                            ("ab_ForcedRank1", dict(force_min_rank1=True), "fused", 1.0, True),
                            ("ab_SubspaceOnly", dict(), "subspace", 1.0, True),
                        ]
                        for ab_name, ab_kw, bmode, nu_val, use_ortho in b69_ablations:
                            for seed in ost_seeds:
                                cfg_ab = OSTConfig(seed=seed, **ab_kw)
                                out_ab = score_ost_fuse(
                                    tr_norm,
                                    hold_norm,
                                    eval_norm,
                                    cfg_ab,
                                    device,
                                    branch_mode=bmode,
                                    nu=nu_val,
                                    use_orthogonal_projection=use_ortho,
                                )
                                fut_ab = (
                                    metric_pool.submit(_eval_metrics_task, (out_ab["score"], eval_y, sw))
                                    if metric_pool is not None
                                    else evaluate_metrics(out_ab["score"], eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
                                )
                                pending.append((ab_name, seed, out_ab["runtime_sec"], out_ab["peak_vram_mb"], "ok", fut_ab))
                elif m in TRANSDUCTIVE_ALGOS:
                    status, payload, sec = _run_classical_with_timeout(m, eval_raw, timeout_sec=args.timeout_sec)
                    if status == "ok":
                        if metric_pool is not None:
                            fut = metric_pool.submit(_eval_metrics_task, (payload, eval_y, sw))
                        else:
                            fut = evaluate_metrics(payload, eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
                        pending.append((m, 42, sec, 0.0, "ok", fut))
                    else:
                        pending.append((m, 42, sec, 0.0, status, None))
                else:
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.perf_counter()
                    score = run_tsbad_detector(m, train_raw, eval_raw, seed=42)
                    sec = float(time.perf_counter() - t0)
                    vram = (
                        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                        if device.type == "cuda" and m != "PCA_Inductive"
                        else 0.0
                    )
                    if metric_pool is not None:
                        fut = metric_pool.submit(_eval_metrics_task, (score, eval_y, sw))
                    else:
                        fut = evaluate_metrics(score, eval_y, tsbad_fn=tsbad_get_metrics, sw=sw)
                    pending.append((m, 42, sec, vram, "ok", fut))

            for m, seed, sec, vram, status, fut in pending:
                metrics = (
                    fut.result()
                    if (metric_pool is not None and status == "ok")
                    else fut
                )
                records.append(
                    {
                        "model": m,
                        "seed": seed,
                        "family": fam,
                        "filename": fname,
                        "sliding_window": sw,
                        "status": status,
                        "runtime_sec": sec,
                        "peak_vram_mb": vram,
                        "metrics": metrics,
                    }
                )
            print(f"[{idx:2d}/{len(datasets)}] Completed {fam}: {tag}")
    finally:
        if metric_pool is not None:
            metric_pool.shutdown()

    out_path = os.path.join(args.output_dir, "balanced_69_run.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"records": records}, f, indent=2)
    print(f"Saved {len(records)} Balanced-69 records to {out_path}")


if __name__ == "__main__":
    main()
