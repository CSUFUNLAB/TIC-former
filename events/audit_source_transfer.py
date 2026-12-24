"""Recompute source-transfer diagnostics from held-back source predictions."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from c2_baselines import LOADS
from self_experiment import metrics
from ticformer.source_views import add_views, identity, view_options, alarm_weight


def verify_selection(val,epochs,patience):
    curve = [v["e2e_mf1"] for v in val["history"]]
    if not 1<=len(curve)<=epochs or not all(0<=v<=1 for v in curve):
        raise ValueError("Invalid validation history")
    best = 0
    for i,v in enumerate(curve):
        if v>curve[best]:
            best = i
        if i-best>=patience:
            break
    if (val["best_epoch"]!=best+1 or i+1!=len(curve)
            or (len(curve)<epochs and i-best<patience)):
        raise ValueError("Incorrect checkpoint selection or early stopping")
    return curve[best]


def check(folder, outer, inner, *flags, seed=42, **view):
    cfg = json.loads((folder/"config.json").read_text())
    expected = identity(*flags,**view)[1]
    if cfg.get("transform") != expected:
        raise ValueError("Mismatched input transform")
    if any(cfg[k] != v for k, v in dict(seed=seed, outer=LOADS[outer], inner=LOADS[inner],
                                        method="struct_full", structural_width=72,
                                        input="kpi37", epochs=18, step=10, clean_weight=alarm_weight(view),
                                        patience=6, lr=.002, batch=128).items()):
        raise ValueError(f"Wrong recipe: {folder}")
    source = Path(cfg["root"])/("fold_"+LOADS[outer])/"val_data"
    y, d = [np.load(source/f"val_{key}.npy", allow_pickle=False) for key in ("y", "y_bg")]
    if set(d) != set(range(4)) - {outer}:
        raise ValueError("Invalid source domains")
    saved = json.loads((folder/"scores.json").read_text())
    val = json.loads((folder/"validation.json").read_text())
    best = verify_selection(val,cfg["epochs"],cfg["patience"])
    scores = []
    for name, mask in (("seen", d != inner), ("unseen", d == inner)):
        with np.load(folder/(name+".npz"), allow_pickle=False) as pred:
            p, c = pred["p"], pred["kind"]
            if (not np.array_equal(pred["y"], y[mask]) or not np.array_equal(pred["d"], d[mask])
                    or p.shape != c.shape or p.shape != y[mask].shape
                    or not ((p >= 0) & (p <= 1)).all() or not np.isin(c, range(1, 7)).all()):
                raise ValueError(f"Invalid predictions: {folder}/{name}")
            row = metrics(y[mask], p, c)
        if any(abs(v-saved[name][k]) > 1e-9 or not np.isfinite(saved[name][k])
               for k,v in row.items()):
            raise ValueError("Prediction mismatch")
        if name == "seen" and not np.isclose(row["e2e_mf1"], best, rtol=0, atol=1e-9):
            raise ValueError("Stored checkpoint does not reproduce validation")
        scores.append([row[k] for k in ("e2e_mf1", "far", "fnr", "type_mf1")])
    return np.array(scores).T.flatten()


def report(root, *flags, **view):
    rows, values = [], []
    for i, outer in enumerate(LOADS):
        for j, inner in enumerate(LOADS):
            if i == j:
                continue
            folder = root/outer/inner
            if not (folder/"scores.json").is_file():
                rows.append(f"| {outer} | {inner} | pending | - | - | - | - | - | - | - |")
                continue
            v = check(folder, i, j, *flags, **view)
            rows.append(f"| {outer} | {inner} | " + " | ".join(f"{x:.5f}" for x in v)+" |")
            values.append(v)
    if len(values) == 12:
        rows.append("| Mean | - | " + " | ".join(f"{x:.5f}" for x in np.mean(values, axis=0))+" |")
    mode = identity(*flags,**view)[2]
    header = f"""# Source-only C2 diagnostic: {mode} ({len(values)}/12)

Seed 42, structural full, 37 inputs. Outer is excluded entirely. Inner is
a held-back source load. The other two loads supply training, normalization
and checkpoint selection. Both columns use chronological validation tails.
Seen scores are selection scores, not unbiased estimates. Type uses true
interference windows. Rows reuse recordings; not independent trials or
paper-comparison scores. No outer test data are evaluated.

| Outer | Inner | E2E seen | E2E inner | FAR seen | FAR inner | FNR seen | FNR inner | Type seen | Type inner |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    return header + "\n".join(rows) + "\n", len(values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path)
    add_views(p)
    p.add_argument("--out", type=Path)
    p.add_argument("--watch", type=int, default=0)
    args = p.parse_args()
    until = time.monotonic() + 3600
    while True:
        view = view_options(args)
        name = identity(**view)[0]
        runs = args.runs or Path("local_runs")/name
        text, count = report(runs, **view)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        else:
            print(text)
        if count == 12 or args.watch <= 0 or time.monotonic() >= until:
            break
        time.sleep(args.watch)
