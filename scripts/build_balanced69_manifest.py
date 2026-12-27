"""Build and signal-hash-verify the Balanced-69 TSB-AD-M manifest."""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ost_fuse.data import ensure_tsbad_m, parse_tsbad_filename
from ost_fuse.metrics import compute_official_sw


def column_hashes(arr: np.ndarray) -> set[str]:
    """Compute SHA-1 fingerprints for each raw feature column rounded to 1e-6."""
    hashes: set[str] = set()
    x_mat = np.asarray(arr, dtype=np.float64)
    for col_idx in range(x_mat.shape[1]):
        rounded = np.round(x_mat[:, col_idx], 6)
        hashes.add(hashlib.sha1(rounded.tobytes()).hexdigest())
    return hashes


def verify_signal_dedup(extract_dir: str, entries: list[dict]) -> dict:
    """Verify zero exact matrix or column overlaps within same-shape (family, n_tr, n_te) pairs."""
    path_map = {}
    for base, _, names in os.walk(extract_dir):
        for fname in names:
            if fname.endswith(".csv"):
                path_map[fname] = os.path.join(base, fname)

    by_shape: dict[tuple, list[tuple[str, set[str]]]] = defaultdict(list)
    for item in entries:
        fname = item["filename"]
        arr = pd.read_csv(path_map[fname]).dropna().values.astype(np.float32)
        key = (item["family"], item["n_tr"], item["n_te"])
        by_shape[key].append((fname, column_hashes(arr[:, :-1])))

    overlaps = []
    for key, group in by_shape.items():
        for i in range(len(group)):
            f1, h1 = group[i]
            for j in range(i + 1, len(group)):
                f2, h2 = group[j]
                shared = len(h1 & h2)
                if shared > 0:
                    overlaps.append({"key": list(key), "f1": f1, "f2": f2, "shared_exact_cols": shared})
    return {
        "checked_pairs": sum(len(g) * (len(g) - 1) // 2 for g in by_shape.values()),
        "overlaps": overlaps,
    }


def _scan_record(fpath: str, fname: str, fam: str, split_idx: int) -> dict | None:
    size_mb = os.path.getsize(fpath) / (1024.0 * 1024.0)
    try:
        arr = pd.read_csv(fpath).dropna().values.astype(np.float32)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) <= split_idx:
        return None
    n_total, n_cols = arr.shape
    n_ch = n_cols - 1
    n_tr = int(split_idx)
    n_te = int(n_total - split_idx)
    if n_ch < 2 or n_te < 500:
        return None
    anom_r = float((arr[split_idx:, -1] > 0).mean())
    if not (0.001 <= anom_r <= 0.45):
        return None
    sw = compute_official_sw(arr[split_idx:, 0])
    return {
        "family": fam,
        "filename": fname,
        "num_channels": int(n_ch),
        "n_tr": n_tr,
        "n_te": n_te,
        "n_total": int(n_total),
        "anom_ratio": round(anom_r, 6),
        "size_mb": round(size_mb, 3),
        "sw": int(sw),
    }


def build_manifest(
    extract_dir: str,
    max_per_family: int = 6,
    max_size_mb: float = 60.0,
    max_rows: int = 250000,
    min_train_rows: int = 250,
) -> dict:
    """Reproduce Balanced-69: filter oversized multi-file series, keep single-file domains,
    deduplicate by (family, n_tr, n_te, round(anom_ratio, 4)), and quantile-sample up to 6 per family.
    """
    filtered_by_fam: dict[str, list[dict]] = defaultdict(list)
    fallback_by_fam: dict[str, list[dict]] = defaultdict(list)

    for base, _, names in os.walk(extract_dir):
        for fname in sorted(names):
            if not fname.endswith(".csv"):
                continue
            parsed = parse_tsbad_filename(fname)
            if not parsed:
                continue
            fam, split_idx = parsed
            if split_idx < min_train_rows:
                continue
            fpath = os.path.join(base, fname)
            size_mb = os.path.getsize(fpath) / (1024.0 * 1024.0)
            within_cap = size_mb <= max_size_mb
            rec = _scan_record(fpath, fname, fam, split_idx)
            if rec is None:
                continue
            if within_cap and rec["n_total"] <= max_rows:
                filtered_by_fam[fam].append(rec)
            else:
                fallback_by_fam[fam].append(rec)

    # Preserve single-file / oversized-only families (e.g., CreditCard, PSM) for 17/17 domain coverage
    all_fams = sorted(set(filtered_by_fam) | set(fallback_by_fam))
    valid_records: list[dict] = []
    for fam in all_fams:
        pool = filtered_by_fam[fam] if filtered_by_fam[fam] else fallback_by_fam[fam]
        valid_records.extend(pool)

    dedup_map: dict[tuple, dict] = {}
    for rec in valid_records:
        key = (rec["family"], rec["n_tr"], rec["n_te"], round(rec["anom_ratio"], 4))
        prev = dedup_map.get(key)
        if prev is None or (rec["num_channels"], prev["filename"]) > (prev["num_channels"], rec["filename"]):
            dedup_map[key] = rec

    by_fam_dedup: dict[str, list[dict]] = defaultdict(list)
    for rec in dedup_map.values():
        by_fam_dedup[rec["family"]].append(rec)

    entries: list[dict] = []
    for fam in sorted(by_fam_dedup):
        cands = sorted(by_fam_dedup[fam], key=lambda r: (r["n_total"], r["num_channels"], r["filename"]))
        if len(cands) <= max_per_family:
            picked = cands
        else:
            idxs = sorted(set(np.linspace(0, len(cands) - 1, max_per_family, dtype=int).tolist()))
            picked = [cands[i] for i in idxs]
        entries.extend(picked)

    return {
        "count": len(entries),
        "families": len(by_fam_dedup),
        "entries": entries,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate and verify the Balanced-69 manifest.")
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--output", default="./results/balanced_69_manifest.json")
    parser.add_argument("--max-per-family", type=int, default=6)
    parser.add_argument("--max-size-mb", type=float, default=60.0)
    parser.add_argument("--max-rows", type=int, default=250000)
    parser.add_argument("--verify-signal-dedup", action="store_true")
    args = parser.parse_args()

    extract_dir = ensure_tsbad_m(args.work_dir)
    manifest = build_manifest(
        extract_dir,
        max_per_family=args.max_per_family,
        max_size_mb=args.max_size_mb,
        max_rows=args.max_rows,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest['count']} series across {manifest['families']} families to {args.output}")
    if args.verify_signal_dedup:
        report = verify_signal_dedup(extract_dir, manifest["entries"])
        print(f"Signal dedup check: pairs={report['checked_pairs']}, overlaps={len(report['overlaps'])}")
        if report["overlaps"]:
            print(json.dumps(report["overlaps"], indent=2))
            raise SystemExit(1)


if __name__ == "__main__":
    main()
