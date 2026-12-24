"""Recount bundled confusion matrices, not a replacement for training."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
FOLDS = {
    "A": ["all"], "C1": ["all"],
    "B1": ["10db", "20db", "25db", "additional_end_devices", "dynamic_gain", "los", "nlos"],
    "B2": ["constant", "random", "reactive"],
    "C2": ["bg2M", "bg10M", "bg20M", "bg35M"],
}


def rows(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(x, y):
    if not math.isclose(x, float(y), abs_tol=1e-10, rel_tol=0):
        raise ValueError(f"Recomputed {x}, recorded {y}")


def recount(p):
    groups = [1, 2, 3] if p == "C2" else [42, 43, 44]
    field = "e2e_mf1" if p.startswith("C") else ("binary_macro_F1" if p == "B2" else "positive_F1")
    by_key = {}
    for row in rows(p):
        key = (int(row["group" if p == "C2" else "seed"]), row["fold"])
        if key in by_key or row.get("protocol", p) != p:
            raise ValueError(f"Duplicate or misidentified {p} {key}")
        cm = json.loads(row["confusion"])
        if isinstance(cm, dict):
            cm = cm["binary"]
        n = 7 if p.startswith("C") else 2
        if len(cm) != n or any(len(r) != n or any(type(x) != int or x < 0 for x in r) for r in cm):
            raise ValueError(f"Bad confusion matrix: {p} {key}")
        f1 = [2 * cm[i][i] / max(1, sum(cm[i]) + sum(r[i] for r in cm)) for i in range(n)]
        value = f1[1] if p in ("A", "B1") else mean(f1)
        check(value, row[field])
        by_key[key] = value
    if set(by_key) != {(g, f) for g in groups for f in FOLDS[p]}:
        raise ValueError(f"Incomplete or unexpected folds: {p}")
    values = [mean(by_key[g, f] for f in FOLDS[p]) for g in groups]
    if p == "C2":
        ref = rows("C2_groups")
        if [int(row["group"]) for row in ref] != groups:
            raise ValueError("C2 group mismatch")
        for x, row in zip(values, ref):
            check(x, row[field])
    return values


if __name__ == "__main__":
    for protocol in ("A", "B1", "B2", "C1", "C2"):
        values = recount(protocol)
        selected = values[0] if protocol == "C2" else mean(values)
        print(protocol, f"selected={selected:.6f} mean={mean(values):.6f} sample_sd={stdev(values):.6f}")
