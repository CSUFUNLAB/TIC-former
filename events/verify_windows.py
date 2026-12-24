"""Independent CSV-to-array checks for the 37-input chronological and held-load runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


LOADS = ("2M", "10M", "20M", "35M")
CLASSES = ("clean",) + tuple("type%d" % i for i in range(1, 7))
# Table I, class by load. The paper counts windows before partitioning.
COUNTS = np.array([
    [1481, 1478, 1478, 1480], [1478, 1480, 1479, 1479],
    [1479, 1483, 1480, 1480], [1483, 1483, 1479, 1479],
    [1481, 1482, 1483, 1481], [1482, 1480, 1479, 1480],
    [1483, 1484, 1483, 1480],
])
FIELDS = ("rel_time target_rssi_mean target_rssi_std target_iat_mean target_iat_std "
          "global_rssi_mean global_rssi_std target_rate_mean target_rate_std "
          "global_is_malformed_mean global_is_malformed_std target_retry_bit_mean "
          "target_retry_bit_std target_nav_duration_mean target_nav_duration_std "
          "target_pkt_count global_nav_duration_mean global_nav_duration_std global_pkt_count "
          "app_throughput_mbps app_jitter_ms app_lost_packets app_total_packets app_loss_percent").split()
PAIRS = ("target_rssi", "global_rssi", "target_rate", "target_nav", "global_nav")
NAMES = FIELDS + [p+s for s in ("_cv", "_range_proxy") for p in PAIRS] + [
    "nav_to_rate_ratio", "retry_to_rate_ratio", "loss_to_pkt_ratio"]


def derive(rows):
    raw = np.array([[float(r[k] or "nan") for k in FIELDS] for r in rows])
    raw[~np.isfinite(raw)] = 0.
    means = raw[:, [1, 5, 7, 13, 16]]
    stds = raw[:, [2, 6, 8, 14, 17]]
    ratios = raw[:, [13, 11, 21]] / (np.abs(raw[:, [7, 7, 22]]) + 1e-6)
    return np.column_stack((raw, stds / (np.abs(means) + 1e-6), 2 * stds, ratios)).astype("f4")


def recordings(root):
    runs = {}
    for cls, name in enumerate(CLASSES):
        for d, load in enumerate(LOADS):
            path, = root.glob(f"exp_{name}_*_bg{load}_round1_merged_kpi.csv")
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = sorted(csv.DictReader(f), key=lambda r: float(r["timestamp"]))
            if len(rows) != COUNTS[cls, d] + 19 or any(
                (r["label"].lower(), r["bg_bw"], r["round"]) != (name, load, "1") for r in rows
            ):
                raise ValueError(f"Recording ID or count mismatch: {path.name}")
            runs[cls, d] = derive(rows[10:])
    return runs


def partition(runs, held):
    parts = {s: [] for s in ("train", "val", "test")}
    for (label, load), rows in runs.items():
        end = len(rows) * 4 // 5
        if held is None:
            bounds = (0, end * 4 // 5, end, len(rows))
        elif load == held:
            bounds = (0, 0, 0, len(rows))
        else:
            bounds = (0, end, len(rows), len(rows))
        for part, start, stop in zip(parts, bounds, bounds[1:]):
            if start == stop:
                continue
            indices = np.arange(start, stop-9)[:, None] + np.arange(10)
            parts[part].append((label, load, rows[indices]))
    return parts


def verify(folder, runs, held):
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if meta["feature_names"] != NAMES or meta["holdout_domain"] != (
            None if held is None else "bg" + LOADS[held]):
        raise ValueError(f"Unexpected features or fold in {folder}")
    parts = partition(runs, held)
    source = np.concatenate([w for _, _, w in parts["train"]]).reshape(-1, 37)
    mean = source.mean(axis=0, dtype=np.float64)
    scale = source.std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1.
    with np.load(folder / "scaler.npz") as stats:
        np.testing.assert_allclose(mean, stats["mean"], rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(scale, stats["scale"], rtol=1e-7, atol=1e-9)
    report = {}
    for part, sequences in parts.items():
        x, y, d = (np.load(folder / (part+"_data") / (part+"_"+k+".npy"), mmap_mode="r")
                   for k in ("X", "y", "y_bg"))
        n = sum(len(w) for _, _, w in sequences)
        if x.shape != (n, 10, 37) or y.shape != (n,) or d.shape != (n,) or meta["split_counts"][part] != n:
            raise ValueError(f"Unexpected array shape in {folder}/{part}")
        offset = 0
        error = 0.
        for cls, load, windows in sequences:
            section = slice(offset, offset + len(windows))
            np.testing.assert_array_equal(y[section], cls)
            np.testing.assert_array_equal(d[section], load)
            # Match float32 rounding between the two in-place scaler operations.
            windows -= mean
            windows /= scale
            np.testing.assert_allclose(x[section], windows, rtol=2e-6, atol=2e-6,
                                       err_msg=f"{folder}/{part} class={cls} load={load}")
            error = max(error, float(np.max(np.abs(x[section] - windows))))
            offset = section.stop
        report[part] = dict(windows=n, max_abs_error=error)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("local_data"))
    args = p.parse_args()
    recordings_by_id = recordings(args.raw)
    results = {"C1": verify(args.data/"C1", recordings_by_id, None)}
    for i, name in enumerate(LOADS):
        results["C2/"+name] = verify(args.data/"C2"/("fold_bg"+name), recordings_by_id, i)
    print(json.dumps(results, indent=2))
