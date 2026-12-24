"""Read-only verification and sealing for the unmodified run.py training snapshot."""
import argparse
import csv
import json
import math
import platform
import sys
import statistics
from pathlib import Path

import run as r
import numpy as np

FILES = ("run.json", "split.json", "history.csv", "batches.csv", "best.npz",
         "predictions.npz", "train_metrics.json", "evaluate_metrics.json")
MANIFEST = "artifact_manifest.sha256"


def check_environment(device):
    version = (sys.version_info[:3], str(r.torch.__version__), np.__version__)
    r.require(platform.python_implementation() == "CPython", "CPython required")
    if device == "cuda":
        r.require(sys.platform == "linux" and version == ((3, 11, 5), "2.6.0+cu124", "1.24.3")
                  and r.torch.cuda.is_available(), "Expected Linux CUDA training environment")
    else:
        r.require(sys.platform == "win32" and platform.machine() == "AMD64"
                  and sys.getwindowsversion().build == 26100
                  and version == ((3, 11, 13), "2.6.0+cpu", "1.26.4"),
                  "Expected Windows CPU training environment")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(a, b, key):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-11):
        raise ValueError(f"{key}: {a} != {b}")


def cm(y, pred, n):
    for x in (y, pred):
        r.require(x.shape == y.shape and x.dtype.kind in "iu" and x.min() >= 0 and x.max() < n,
                  "Bad class index")
    a = np.zeros((n, n), dtype=np.int64)
    np.add.at(a, (y, pred), 1)
    return a


def f1(a):
    return [2 * int(a[i, i]) / max(1, int(a[i].sum() + a[:, i].sum())) for i in range(len(a))]


def recompute(p, data, split, smoke):
    y, ids, prob, kind = (data[k] for k in ("y", "ids", "alarm", "types"))
    r.require(y.ndim == 1 and len(y) > 0 and len(ids) == len(y) == len(np.unique(ids, axis=0))
              and r.digest_array(y, ids) == split["test_id_hash"], "Test identity mismatch")
    r.require(np.bincount(y).tolist() == split["evaluated_counts"] and
              (smoke or split["counts"]["test"] == split["evaluated_counts"]), "Incomplete test")
    r.require(prob.shape == kind.shape == y.shape and np.all((prob >= 0) & (prob <= 1)), "Bad alarm")
    jam, fired = y > 0, (prob >= 0.5).astype("i8")
    b = cm(jam.astype("i8"), fired, 2)
    tn, fp, fn, tp = map(int, b.flat)
    scores = dict(FAR=fp/max(1, tn+fp), FNR=fn/max(1, tp+fn))
    if p.startswith("C"):
        t, e = cm(y[jam]-1, kind[jam], 6), cm(y, fired*(kind+1), 7)
        scores.update(alarm_F1=f1(b)[1], type_macro_F1=statistics.mean(f1(t)),
                      E2E_macro_F1=statistics.mean(f1(e)))
        return scores, dict(alarm=b.tolist(), type=t.tolist(), final=e.tolist())
    r.require(y.max() <= 1, "Nonbinary target")
    scores.update(accuracy=(tn+tp)/len(y), precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                  positive_F1=f1(b)[1], binary_macro_F1=statistics.mean(f1(b)))
    return scores, {"binary": b.tolist()}


def verify_results(root, p, smoke):
    settings = r.settings(p, smoke)
    dataset = "self_collected" if p.startswith("C") else "jamshield"
    hashes = {x["filename"]: x["sha256"] for x in rows(r.ROOT/"manifest.csv") if x["dataset"] == dataset}
    folds = rows(root/"folds.csv")
    by_fold = {(int(x["seed"]), x["fold"]): x for x in folds}
    r.require(len(folds) == len(by_fold) == len(r.SEEDS)*len(r.FOLDS[p]), "Fold count")
    results = {}
    environment = None
    for seed in r.SEEDS:
        for fold in r.FOLDS[p]:
            d = root/str(seed)/fold
            meta, split = read(d/"run.json"), read(d/"split.json")
            r.require((meta["seed"], meta["fold"], meta["settings"]) == (seed, fold, settings),
                      f"Wrong source/configuration: {d}")
            environment = environment or meta["environment"]
            r.require(meta["workers"] == 0 and meta["environment"] == environment
                      and split["hashes"] == hashes, "Environment or raw data mismatch")
            for name in FILES[1:6]:
                r.require(meta[name] == r.digest(d/name), f"Hash mismatch: {d/name}")
            history = rows(d/"history.csv")
            val = [float(row["validation_macro_F1"]) for row in history]
            cfg = settings["config"]
            best = int(np.argmax(val))+1
            r.require(np.isfinite(val).all() and best == meta["best_epoch"]
                      and max(val) == meta["val_macro_F1"] and len(val) <= cfg["epochs"]
                      and (len(val) == cfg["epochs"] or len(val)-best == cfg["patience"]),
                      "Epoch selection or budget mismatch")
            for i, row in enumerate(history, 1):
                r.require(int(row["epoch"]) == i and math.isfinite(float(row["train_loss"])), "History")
                check(row["grl_scale"], r.grl_scale(cfg, i), "GRL")
            r.check_batches(d, meta, split, len(history))
            if p in ("B1", "B2"):
                r.require(not meta["source_domains"] and fold not in split["proxy_train_counts"]
                          and split["counts"]["train"] == [min(split["downsampling"]["original_counts"])]*2,
                          "Invalid public holdout or balance")
            with np.load(d/"predictions.npz", allow_pickle=False) as data:
                scores, conf = recompute(p, data, split, smoke)
            entry = by_fold[seed, fold]
            r.require(entry["protocol"] == p and json.loads(entry["confusion"]) == conf, "Fold confusion")
            for k, v in scores.items():
                check(entry[k], v, k)
            for name in FILES[-2:]:
                report = read(d/name)
                r.require(report["confusion"] == conf, f"Confusion mismatch: {name}")
                for k, v in scores.items():
                    check(report["metrics"][k], v, k)
            results[seed, fold] = scores
    table = rows(root/"scores.csv")
    r.require({x["metric_name"] for x in table} == set(r.TARGETS[p]) and
              len(table) == len(r.TARGETS[p]), "Score coverage")
    for row in table:
        k = row["metric_name"]
        r.require(row["protocol"] == p and row["source"] == ("smoke_not_evidence" if smoke else
                  "fresh_predictions"), "Wrong score source")
        values = [results[s,k][r.PRIMARY[p]] if k in r.LOADS else
                  statistics.mean(results[s,f][k] for f in r.FOLDS[p]) for s in r.SEEDS]
        mean, sd = statistics.mean(values), statistics.stdev(values)
        for s, v in zip(r.SEEDS, values):
            check(row[f"seed{s}"], v, k)
        check(row["mean"], mean, k)
        check(row["sample_sd"], sd, k)
        if not smoke:
            paper = r.TARGETS[p][k]
            check(row["paper"], paper, k)
            check(row["signed_gap"], mean-paper, k)
            check(row["abs_gap"], abs(mean-paper), k)
            if k in r.PAPER_SD.get(p, {}):
                ref = r.PAPER_SD[p][k]
                check(row["paper_sd"], ref, k)
                check(row["sd_gap"], abs(sd-ref), k)
            else:
                r.require(row["sd_gap"] == "N/A", "Missing paper SD must not be invented")
        print(p, k, f"mean={mean:.8f} sample_sd={sd:.8f}", flush=True)


def seal(root, p, smoke, create):
    names = ["scores.csv", "folds.csv"] + [
        f"{seed}/{fold}/{file}" for seed in r.SEEDS for fold in r.FOLDS[p] for file in FILES]
    def fingerprints():
        return "".join(f"{r.digest(root/name)}  {name}\n" for name in sorted(names)).encode("ascii")
    path = root/MANIFEST
    initial = fingerprints()
    if path.exists() or not create:
        r.require(path.read_bytes() == initial, "Manifest mismatch: refusing to overwrite")
    verify_results(root, p, smoke)
    r.require(initial == fingerprints(), "Files changed during verification")
    if create and not path.exists():
        with path.open("xb") as f:
            f.write(initial)
    r.require(path.read_bytes() == initial, "Manifest changed")
    print("Verified", len(names), "files;", path, r.digest(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "train", "evaluate", "create-manifest", "verify"])
    parser.add_argument("protocol", choices=r.FOLDS)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    p = args.protocol
    folder = args.out / ("smoke" if args.smoke else "fresh") / p
    if args.action in ("verify", "create-manifest"):
        seal(folder, p, args.smoke, args.action == "create-manifest")
        return
    r.require(not (folder/MANIFEST).exists(), "Choose a new output location for a sealed run")
    check_environment(args.device)
    r.require(args.raw is not None, "Supply --raw")
    if args.action == "prepare":
        args.smoke = False
    args.workers = 0
    r.torch.set_num_threads(2)
    r.experiment(args)


if __name__ == "__main__":
    main()
