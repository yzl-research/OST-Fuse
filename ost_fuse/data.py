import os
import re
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


CROSS11_FILES = {
    "CATSv2": "138_CATSv2_id_1_Sensor_tr_16568_1st_16668.csv",
    "CreditCard": "137_CreditCard_id_1_Finance_tr_500_1st_541.csv",
    "GECCO": "173_GECCO_id_1_Sensor_tr_16165_1st_16265.csv",
    "GHL": "032_GHL_id_1_Sensor_tr_50000_1st_65001.csv",
    "Genesis": "001_Genesis_id_1_Sensor_tr_4055_1st_15538.csv",
    "LTDB": "079_LTDB_id_1_Medical_tr_3618_1st_3718.csv",
    "MITDB": "019_MITDB_id_1_Medical_tr_37500_1st_103211.csv",
    "OPPORTUNITY": "129_OPPORTUNITY_id_1_HumanActivity_tr_1801_1st_1901.csv",
    "PSM": "115_PSM_id_1_Facility_tr_50000_1st_129872.csv",
    "SVDB": "084_SVDB_id_1_Medical_tr_12973_1st_13073.csv",
    "TAO": "116_TAO_id_1_Environment_tr_500_1st_3.csv",
}


class LazyWindowDataset(Dataset):
    def __init__(self, series: np.ndarray, window_size: int, stride: int = 1):
        self.series = torch.from_numpy(np.ascontiguousarray(series, dtype=np.float32))
        self.window_size = int(window_size)
        self.stride = max(1, int(stride))
        self.n_windows = max(0, (len(series) - self.window_size) // self.stride + 1)

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = idx * self.stride
        return self.series[start : start + self.window_size]


def causal_pad(arr: np.ndarray, window_size: int) -> np.ndarray:
    pad = np.repeat(arr[:1], window_size - 1, axis=0)
    return np.concatenate([pad, arr], axis=0)


def parse_tsbad_filename(fname: str):
    match = re.search(r"_tr_(\d+)_1st_(\d+)\.csv$", fname)
    if not match:
        return None
    split_idx = int(match.group(1))
    parts = fname.split("_")
    family = parts[1] if (len(parts) > 1 and parts[0].isdigit()) else parts[0]
    return family, split_idx


def ensure_tsbad_m(work_dir: str) -> str:
    zip_path = os.path.join(work_dir, "TSB-AD-M.zip")
    extract_dir = os.path.join(work_dir, "TSB-AD-M")
    url = "https://www.thedatum.org/datasets/TSB-AD-M.zip"
    if not os.path.exists(extract_dir) or not os.listdir(extract_dir):
        os.makedirs(work_dir, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(zip_path, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    return extract_dir


def prepare_chronological_splits(train_raw: np.ndarray, eval_raw: np.ndarray):
    split_idx = int(0.8 * len(train_raw))
    tr_arr, hold_arr = train_raw[:split_idx], train_raw[split_idx:]
    scaler = StandardScaler().fit(tr_arr)
    tr_norm = np.nan_to_num(scaler.transform(tr_arr).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    hold_norm = np.nan_to_num(scaler.transform(hold_arr).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    eval_norm = np.nan_to_num(scaler.transform(eval_raw).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return tr_arr, hold_arr, tr_norm, hold_norm, eval_norm


def fit_full_train_zscore(train_raw: np.ndarray, eval_raw: np.ndarray):
    scaler = StandardScaler().fit(train_raw)
    tr_z = np.nan_to_num(scaler.transform(train_raw).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ev_z = np.nan_to_num(scaler.transform(eval_raw).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return tr_z, ev_z


def select_primary_20(extract_dir: str):
    by_family = {}
    for base, _, names in os.walk(extract_dir):
        for name in sorted(names):
            if not name.endswith(".csv"):
                continue
            parsed = parse_tsbad_filename(name)
            if not parsed:
                continue
            fam, split_idx = parsed
            if split_idx < 1000:
                continue
            by_family.setdefault(fam, []).append((os.path.join(base, name), name, split_idx))

    preferred = ["SMD", "MSL", "SMAP", "SWaT", "Daphnet", "Genesis", "Exathlon", "GECCO", "OPPORTUNITY", "TAO", "MITDB", "SVDB"]
    ordered_fams = [f for f in preferred if f in by_family] + [f for f in sorted(by_family.keys()) if f not in preferred]

    dev_by_family = {}
    for fam in ordered_fams:
        for fpath, fname, split_idx in by_family[fam]:
            if os.path.getsize(fpath) / (1024 * 1024) > 25.0:
                continue
            try:
                arr = pd.read_csv(fpath).dropna().values.astype(np.float32)
                if arr.ndim != 2 or arr.shape[1] < 6:
                    continue
                x_all, y_all = arr[:, :-1], (arr[:, -1] > 0).astype(np.int32)
                n_ch = x_all.shape[1]
                if not (5 <= n_ch <= 80) or (len(x_all) - split_idx) < 1000 or len(x_all) > 50000:
                    continue
                eval_y = y_all[split_idx:]
                if not (0.005 <= float(eval_y.mean()) <= 0.45):
                    continue
                dev_by_family.setdefault(fam, []).append((fam, fname, x_all[:split_idx], x_all[split_idx:], eval_y))
                if len(dev_by_family[fam]) >= 3:
                    break
            except Exception:
                continue

    dev_selected = [dev_by_family[fam][0] for fam in ordered_fams if fam in dev_by_family][:10]
    idx_round = 1
    while len(dev_selected) < 10 and idx_round < 3:
        added = False
        for fam in ordered_fams:
            if fam in dev_by_family and len(dev_by_family[fam]) > idx_round and len(dev_selected) < 10:
                dev_selected.append(dev_by_family[fam][idx_round])
                added = True
        if not added:
            break
        idx_round += 1

    picked_fnames = {item[1] for item in dev_selected}
    dev_fams = {item[0] for item in dev_selected}
    unseen_selected = []
    for fam in ordered_fams:
        if fam in dev_fams or len(unseen_selected) >= 10:
            continue
        for fpath, fname, split_idx in by_family[fam]:
            if fname in picked_fnames or os.path.getsize(fpath) / (1024 * 1024) > 35.0:
                continue
            try:
                arr = pd.read_csv(fpath).dropna().values.astype(np.float32)
                if arr.ndim != 2 or arr.shape[1] < 4:
                    continue
                x_all, y_all = arr[:, :-1], (arr[:, -1] > 0).astype(np.int32)
                n_ch = x_all.shape[1]
                if not (3 <= n_ch <= 128) or (len(x_all) - split_idx) < 1000 or len(x_all) > 60000:
                    continue
                eval_y = y_all[split_idx:]
                if not (0.005 <= float(eval_y.mean()) <= 0.45):
                    continue
                unseen_selected.append((fam, fname, x_all[:split_idx], x_all[split_idx:], eval_y))
                picked_fnames.add(fname)
                break
            except Exception:
                continue

    rem_by_fam = {}
    if len(unseen_selected) < 10:
        for fam in ordered_fams:
            for fpath, fname, split_idx in by_family[fam]:
                if fname in picked_fnames or os.path.getsize(fpath) / (1024 * 1024) > 25.0:
                    continue
                try:
                    arr = pd.read_csv(fpath).dropna().values.astype(np.float32)
                    if arr.ndim != 2 or arr.shape[1] < 6:
                        continue
                    x_all, y_all = arr[:, :-1], (arr[:, -1] > 0).astype(np.int32)
                    n_ch = x_all.shape[1]
                    if not (5 <= n_ch <= 80) or (len(x_all) - split_idx) < 1000 or len(x_all) > 50000:
                        continue
                    eval_y = y_all[split_idx:]
                    if not (0.005 <= float(eval_y.mean()) <= 0.45):
                        continue
                    rem_by_fam.setdefault(fam, []).append((fam, fname, x_all[:split_idx], x_all[split_idx:], eval_y))
                    if len(rem_by_fam[fam]) >= 10:
                        break
                except Exception:
                    continue

    idx_round = 0
    while len(unseen_selected) < 10 and idx_round < 10:
        added = False
        for fam in ordered_fams:
            if fam in rem_by_fam and len(rem_by_fam[fam]) > idx_round and len(unseen_selected) < 10:
                cand = rem_by_fam[fam][idx_round]
                if cand[1] not in picked_fnames:
                    unseen_selected.append(cand)
                    picked_fnames.add(cand[1])
                    added = True
        if not added:
            break
        idx_round += 1

    fam_counts = {}
    final_list = []
    for split_group, bucket in (("dev_10", dev_selected), ("unseen_10", unseen_selected)):
        for fam, fname, tr, te, y in bucket:
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            tag = fam if fam_counts[fam] == 1 else f"{fam}_{fam_counts[fam]}"
            final_list.append((split_group, fam, tag, fname, tr, te, y))
    return final_list


def load_cross_11(extract_dir: str):
    wanted = set(CROSS11_FILES.values())
    path_map = {}
    for base, _, names in os.walk(extract_dir):
        for name in names:
            if name in wanted:
                path_map[name] = os.path.join(base, name)
    records = []
    for fam, fname in CROSS11_FILES.items():
        fpath = path_map[fname]
        _, split_idx = parse_tsbad_filename(fname)
        arr = pd.read_csv(fpath).dropna().values.astype(np.float32)
        x_all, y_all = arr[:, :-1], (arr[:, -1] > 0).astype(np.int32)
        records.append(("cross_11", fam, fam, fname, x_all[:split_idx], x_all[split_idx:], y_all[split_idx:]))
    return records


def load_balanced_69(extract_dir: str, manifest_path: str):
    import json

    manifest = json.loads(open(manifest_path, "r", encoding="utf-8").read())
    if isinstance(manifest, dict):
        if "entries" in manifest:
            entries = manifest["entries"]
        elif "series" in manifest:
            entries = manifest["series"]
        else:
            raise ValueError(f"Unsupported manifest keys in {manifest_path}: {list(manifest.keys())}")
    else:
        entries = manifest
    path_map = {}
    for base, _, names in os.walk(extract_dir):
        for name in names:
            if name.endswith(".csv"):
                path_map[name] = os.path.join(base, name)

    records = []
    for item in entries:
        fname = item["filename"]
        fam = item["family"]
        fpath = path_map[fname]
        _, split_idx = parse_tsbad_filename(fname)
        arr = pd.read_csv(fpath).dropna().values.astype(np.float32)
        x_all, y_all = arr[:, :-1], (arr[:, -1] > 0).astype(np.int32)
        records.append(("balanced_69", fam, fname, fname, x_all[:split_idx], x_all[split_idx:], y_all[split_idx:]))
    return records
