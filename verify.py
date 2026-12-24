"""Independent scoring: predictions -> counts -> folds -> seeds. No training imports."""

import csv
import json
from statistics import mean, stdev
from pathlib import Path

import numpy as np
from prepare import FOLDS, CLASSES, LOADS, digest

SEEDS = (42, 43, 44)
THRESHOLD, TOLERANCE = 0.5, 0.02
PRIMARY = {
    "A": "positive_F1",
    "B1": "positive_F1",
    "B2": "binary_macro_F1",
    "C1": "E2E_macro_F1",
    "C2": "E2E_macro_F1",
}
TARGETS = {
    "A": {
        "accuracy": 0.969,
        "precision": 0.988,
        "recall": 0.966,
        "positive_F1": 0.977,
        "FAR": 0.025,
        "FNR": 0.034,
    },
    "B1": {"positive_F1": 0.938, "FAR": 0.021, "FNR": 0.082},
    "B2": {"binary_macro_F1": 0.954, "FAR": 0.066, "FNR": 0.069},
    "C1": {"alarm_F1": 0.989, "FAR": 0.083, "type_macro_F1": 0.927, "E2E_macro_F1": 0.921},
    "C2": {
        "alarm_F1": 0.957,
        "type_macro_F1": 0.887,
        "E2E_macro_F1": 0.858,
        "bg2M": 0.863,
        "bg10M": 0.902,
        "bg20M": 0.793,
        "bg35M": 0.875,
    },
}
TABLE = {"A": "V", "B1": "VI", "B2": "VI", "C1": "II", "C2": "IV"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matrix(y, pred, n):
    require(y.shape == pred.shape and y.ndim == 1 and len(y) > 0, "Bad dimensions")
    require(
        all(a.dtype.kind in "iu" and a.min() >= 0 and a.max() < n for a in (y, pred)), "Bad labels"
    )
    return np.bincount(y * n + pred, minlength=n * n).reshape(n, n)


def f1(cm):
    require(cm.dtype.kind in "iu" and cm.min() >= 0 and cm.sum() > 0, "Invalid counts")
    den = cm.sum(0) + cm.sum(1)
    return np.divide(2.0 * cm.diagonal(), den, out=np.zeros(len(cm)), where=den > 0)


def measure(p, y, alarm, types):
    require(
        alarm.shape == y.shape and np.isfinite(alarm).all() and np.all((alarm >= 0) & (alarm <= 1)),
        "Invalid probabilities",
    )
    fired = (alarm >= THRESHOLD).astype("i8")
    jam = y > 0
    binary = matrix(jam.astype("i8"), fired, 2)
    tn, fp, fn, tp = map(int, binary.flat)
    scores = dict(FAR=fp / max(1, tn + fp), FNR=fn / max(1, tp + fn))
    if not p.startswith("C"):
        require(np.array_equal(y, jam), "Nonbinary target")
        scores.update(
            accuracy=(tn + tp) / len(y),
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, tp + fn),
            positive_F1=f1(binary)[1],
            binary_macro_F1=f1(binary).mean(),
        )
        return scores, {"binary": binary.tolist()}
    # Stage 2 is evaluated on ALL actual interference, regardless of the alarm.
    type_cm = matrix(y[jam] - 1, types[jam], 6)
    final = matrix(y, fired * (types + 1), 7)
    scores.update(
        alarm_F1=f1(binary)[1], type_macro_F1=f1(type_cm).mean(), E2E_macro_F1=f1(final).mean()
    )
    return scores, dict(alarm=binary.tolist(), type=type_cm.tolist(), final=final.tolist())


def summary(p, method, key, values, ref, source):
    private = p.startswith("C")
    labels = CLASSES if private else ("clean", "interference")
    if key == "type_macro_F1":
        labels = CLASSES[1:]
    elif key in ("FAR", "alarm_F1"):
        labels = ("clean", "interference")
    mu = mean(values.values())
    gap = abs(mu - ref)
    return dict(
        protocol=p,
        table=TABLE[p],
        method=method,
        metric_name=key,
        classes="|".join(labels),
        positive_class="interference" if len(labels) == 2 and key != "binary_macro_F1" else "N/A",
        stage1_threshold=(
            "not used"
            if key == "type_macro_F1"
            else (
                "not recoverable from counts"
                if source.startswith("archive") and private
                else THRESHOLD
            )
        ),
        aggregation="fixed fold" if key in LOADS else "equal fold mean then equal seed mean",
        seed42=values.get("42", ""),
        seed43=values.get("43", ""),
        seed44=values.get("44", ""),
        mean=mu,
        sample_sd=stdev(values.values()) if len(values) == 3 else "",
        sd_formula="sqrt(sum((seed_mean-grand_mean)^2)/(n-1)), n=3" if len(values) == 3 else "N/A",
        paper=ref,
        abs_gap=gap,
        tolerance=TOLERANCE,
        within_tolerance=gap <= TOLERANCE + 1e-12,
        source=source,
    )


def recount(root, p, out):
    archive = root / "archive"
    records = {}
    if p.startswith("C"):
        for key, item in json.loads((archive / (p + ".json")).read_text(encoding="utf-8")).items():
            name = {"tic": "TIC-Former + event prior", "ensemble": "V22 Combined (ensemble)"}.get(
                key, item["name"]
            )
            records[name] = (item["paper"], item["counts"])
        if p == "C2":
            records["TIC-Former Direct"] = (
                TARGETS[p][PRIMARY[p]],
                json.loads((archive / "direct.json").read_text(encoding="utf-8")),
            )
    else:
        with (archive / "comparison.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["protocol"] == p:
                    records[r["method"]] = (float(r["paper"]), {})
        with (archive / "folds.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["protocol"] == p:
                    group = records[r["method"]][1].setdefault(r["seed"], {})
                    require(r["fold"] not in group, "Duplicate fold")
                    group[r["fold"]] = np.array(
                        [int(r[k]) for k in ("tn", "fp", "fn", "tp")]
                    ).reshape(2, 2)
    rows = []
    for method, (target, counts) in records.items():
        values = {}
        require(
            set(counts) == ({"ensemble"} if method.startswith("V22") else {"42", "43", "44"}),
            "Missing seeds",
        )
        for seed, folds in counts.items():
            require(set(folds) == set(FOLDS[p]), "Missing fold")
            n = 7 if p.startswith("C") else 2
            require(all(np.shape(cm) == (n, n) for cm in folds.values()), "Bad dimensions")
            scores = [f1(np.array(cm)) for cm in folds.values()]
            values[seed] = mean(float(s[1] if p in ("A", "B1") else s.mean()) for s in scores)
        row = summary(p, method, PRIMARY[p], values, target, "archive_counts_only")
        rows.append(row)
        print(p, method, round(row["mean"], 6), "archive only")
    write_rows(out / p / "scores.csv", rows)


def verify(p, folder, smoke, expected):
    results, fold_rows = {}, []
    for seed in SEEDS:
        results[seed] = {}
        for fold in FOLDS[p]:
            run = folder / str(seed) / fold
            meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
            require(
                meta["settings"] == expected and meta["seed"] == seed and meta["fold"] == fold,
                "Wrong configuration: " + str(run),
            )
            for k in ("best.npz", "predictions.npz", "history.csv", "split.json"):
                require(meta[k] == digest(run / k), "File changed: " + str(run / k))
            split = json.loads((run / "split.json").read_text(encoding="utf-8"))
            with (run / "history.csv").open(encoding="utf-8") as f:
                history = list(csv.DictReader(f))
            val = [float(item["validation_macro_F1"]) for item in history]
            require(
                len(val) > 0
                and np.isfinite(val).all()
                and int(np.argmax(val)) + 1 == meta["best_epoch"]
                and max(val) == meta["val_macro_F1"],
                "Bad checkpoint selection",
            )
            cfg = expected["config"]
            require(
                len(val) == cfg["epochs"] or len(val) - meta["best_epoch"] == cfg["patience"],
                "Incomplete training",
            )
            with np.load(run / "predictions.npz", allow_pickle=False) as data:
                y, ids = data["y"], data["ids"]
                require(
                    np.bincount(y).tolist() == split["evaluated_counts"]
                    and len(np.unique(ids, axis=0)) == len(y),
                    "Bad test set",
                )
                if not smoke:
                    require(
                        split["counts"]["test"] == split["evaluated_counts"], "Incomplete test set"
                    )
                require(digest_array(y, ids) == split["test_id_hash"], "Test identity mismatch")
                vals, cm = measure(p, y, data["alarm"], data["types"])
                logged = json.loads((run / "train_metrics.json").read_text(encoding="utf-8"))
                require(
                    cm == logged["confusion"] and vals == logged["metrics"],
                    "Training report differs",
                )
            results[seed][fold] = vals
            fold_rows.append(
                dict(protocol=p, seed=seed, fold=fold, **vals, confusion=json.dumps(cm))
            )
    rows = []
    for key, ref in TARGETS[p].items():
        values = {
            str(s): (
                v[key][PRIMARY[p]] if key in LOADS else mean(float(f[key]) for f in v.values())
            )
            for s, v in results.items()
        }
        row = summary(
            p,
            "TIC-Former",
            key,
            values,
            ref,
            "smoke_not_evidence" if smoke else "fresh_predictions",
        )
        if smoke:
            for field in ("paper", "abs_gap", "within_tolerance"):
                row[field] = "N/A"
        rows.append(row)
    write_rows(folder / "folds.csv", fold_rows)
    write_rows(folder / "scores.csv", rows)
    if smoke:
        print(p, "smoke only; not paper verification")
        return True
    for r in rows:
        print(p, r["metric_name"], r["mean"], r["abs_gap"], r["within_tolerance"])
    return all(r["within_tolerance"] for r in rows)


def digest_array(y, ids):
    import hashlib

    return hashlib.sha256(y.tobytes() + ids.tobytes()).hexdigest()
