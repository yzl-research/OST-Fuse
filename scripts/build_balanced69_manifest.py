"""Build and optionally signal-hash-verify the Balanced-69 TSB-AD-M manifest."""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ost_fuse.data import ensure_tsbad_m, parse_tsbad_filename


def extract_first_anom(fname: str) -> int:
    match = re.search(r"_1st_(\d+)\.csv$", fname)
    return int(match.group(1)) if match else -1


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

    by_shape: dict[tuple, list[tuple[str, np.ndarray, set[str]]]] = defaultdict(list)
    for item in entries:
        fname = item["filename"]
        arr = pd.read_csv(path_map[fname]).dropna().values.astype(np.float32)
        x_all = arr[:, :-1]
        key = (item["family"], item["n_tr"], item["n_te"])
        by_shape[key].append((fname, x_all, column_hashes(x_all)))

    overlaps = []
    for key, group in by_shape.items():
        for i in range(len(group)):
            f1, x1, h1 = group[i]
            for j in range(i + 1, len(group)):
                f2, x2, h2 = group[j]
                shared = len(h1 & h2)
                if shared > 0:
                    overlaps.append({"key": list(key), "f1": f1, "f2": f2, "shared_exact_cols": shared})
    return {"checked_pairs": sum(len(g) * (len(g) - 1) // 2 for g in by_shape.values()), "overlaps": overlaps}


def build_manifest(extract_dir: str, max_per_family: int = 6) -> dict:
    """Deduplicate TSB-AD-M series by (family, n_tr, n_te, 1st_anom) and cap per family."""
    by_family: dict[str, list[dict]] = defaultdict(list)
    seen_sigs: set[tuple] = set()

    for base, _, names in os.walk(extract_dir):
        for fname in sorted(names):
            if not fname.endswith(".csv"):
                continue
            parsed = parse_tsbad_filename(fname)
            if not parsed:
                continue
            fam, split_idx = parsed
            fpath = os.path.join(base, fname)
            try:
                arr = pd.read_csv(fpath).dropna().values
            except Exception:
                continue
            if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) <= split_idx:
                continue
            n_tr = int(split_idx)
            n_te = int(len(arr) - split_idx)
            first_anom = extract_first_anom(fname)
            anom_ratio = float((arr[split_idx:, -1] > 0).mean())
            if anom_ratio <= 0.0:
                continue
            sig = (fam, n_tr, n_te, first_anom)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            by_family[fam].append(
                {
                    "family": fam,
                    "filename": fname,
                    "num_channels": int(arr.shape[1] - 1),
                    "n_tr": n_tr,
                    "n_te": n_te,
                    "anom_ratio": anom_ratio,
                }
            )

    entries = []
    for fam in sorted(by_family):
        entries.extend(by_family[fam][:max_per_family])
    return {
        "count": len(entries),
        "families": len(by_family),
        "entries": entries,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate and verify the Balanced-69 manifest.")
    parser.add_argument("--work-dir", default="./data_cache")
    parser.add_argument("--output", default="./results/balanced_69_manifest.json")
    parser.add_argument("--max-per-family", type=int, default=6)
    parser.add_argument("--verify-signal-dedup", action="store_true")
    args = parser.parse_args()

    extract_dir = ensure_tsbad_m(args.work_dir)
    manifest = build_manifest(extract_dir, max_per_family=args.max_per_family)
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
