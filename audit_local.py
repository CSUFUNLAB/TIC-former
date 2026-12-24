"""Optional custodian check of old local evidence. No weights are deserialized."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from prepare import digest, LOADS
from verify import f1, matrix, require, write_rows, SEEDS

ROOT = Path(__file__).resolve().parent / "archive"
NAMES = {
    "TIC-Former": "tic",
    "DLinear": "dlinear",
    "TimesNet": "timesnet",
    "iTransformer": "itransformer",
    "TimeMixer": "timemixer",
    "SEED-TSC": "seed",
    "SoftShape": "softshape",
    "APTF": "aptf",
    "APTF + CDANN": "aptf_cdann",
    "JamShield (offline adaptation)": "jamshield",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def audit(base, out):
    rows = []
    selected = []
    direct = {}

    def selection(p, s, fold, loc):
        public = not p.startswith("C")
        data = read(loc / ("selection.json" if public else "validation.json"))
        extra = read(loc / "selection.json") if p == "C1" else None
        curve = data["history"] if public else [h["e2e_mf1"] for h in data["history"]]
        selected.append(
            dict(
                protocol=p,
                seed=s,
                fold=fold,
                lr=0.002,
                epochs_cap=12 if public else 18,
                batch=256 if public else 128,
                selected_epoch=data.get("epoch", data.get("best_epoch")),
                validation_metric=data.get("metric", "e2e_mf1"),
                validation_curve=curve,
                prior_selection=extra,
            )
        )

    def record(p, name, s, fold, cm, file, weight=None, epoch="", extra=""):
        vals = f1(cm)
        score = vals[1] if p in ("A", "B1") else vals.mean()
        rows.append(
            dict(
                protocol=p,
                method=name,
                seed=s,
                fold=fold,
                epoch=epoch,
                score=score,
                evidence=file.relative_to(base).as_posix(),
                sha256=digest(file),
                weights_sha256=digest(weight) if weight else "",
                note=extra,
            )
        )

    with (ROOT / "folds.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p, name, s, fold = [r[k] for k in ("protocol", "method", "seed", "fold")]
            key = NAMES[name]
            loc = (
                base
                / "github_fit_01"
                / ("fresh" if key == "tic" else "baselines")
                / p
                / key
                / s
                / fold
            )
            weight = loc / ("chosen.joblib" if key == "jamshield" else "best.pth")
            require(digest(weight) == r["weight_sha256"], str(weight))
            file = loc / "predictions.npz"
            with np.load(file) as z:
                require(np.isfinite(z["prob"]).all(), str(file))
                cm = matrix(z["y"].astype("i8"), (z["prob"] >= 0.5).astype("i8"), 2)
            require(cm.ravel().tolist() == [int(r[k]) for k in ("tn", "fp", "fn", "tp")], str(file))
            record(p, name, s, fold, cm, file, weight, r["selected_epoch_or_model"], "compact")
            if key == "tic":
                selection(p, s, fold, loc)
    require(len(rows) == 297, "Missing compact runs")
    c1 = read(ROOT / "C1.json")["tic"]["counts"]
    for s in map(str, SEEDS):
        loc = base / "c1_v21_scaled_suite" / "tic" / s / "all"
        sel = read(loc / "selection.json")
        selection("C1", s, "all", loc)
        require(sel["alpha"] == sel["grid"][int(np.argmax(sel["validation"]))], "Bad scale")
        file = loc / "predictions.npz"
        with np.load(file) as z:
            cm = matrix(
                z["y"].astype("i8"), ((z["alarm_prob"] >= 0.5) * z["type_pred"]).astype("i8"), 7
            )
        require(cm.tolist() == c1[s]["all"], str(file))
        record(
            "C1",
            "TIC-Former + event prior",
            s,
            "all",
            cm,
            file,
            loc / "best.pth",
            read(loc / "validation.json")["best_epoch"],
            "alpha=" + str(sel["alpha"]),
        )
    for fold in LOADS:
        for s in map(str, SEEDS):
            loc = base / "tic_C2_direct_01" / fold / "tic" / s
            file = loc / "test.json"
            data = read(file)
            direct.setdefault(s, {})[fold] = data["counts"]
            selection("C2", s, fold, loc)
            cm = np.array(data["counts"])
            require(
                str(data["seed"]) == s
                and data["fold"] == fold
                and abs(f1(cm).mean() - data["test"]["e2e_mf1"]) < 1e-9,
                str(file),
            )
            record(
                "C2",
                "TIC-Former Direct",
                s,
                fold,
                cm,
                file,
                loc / "best.pth",
                data["epoch"],
                "counts only",
            )
        file = base / "c2_v22_combined" / (fold + ".npz")
        with np.load(file) as z:
            require(
                np.array_equal(z["kind"], z["votes"].mean(0).argmax(1) + 1), "Type voting mismatch"
            )
            cm = matrix(z["y"].astype("i8"), (z["combined"] * z["kind"]).astype("i8"), 7)
        require(
            cm.tolist() == read(ROOT / "C2.json")["ensemble"]["counts"]["ensemble"][fold], str(file)
        )
        record(
            "C2",
            "V22 Combined",
            "ensemble",
            fold,
            cm,
            file,
            extra="branch fusion; not a single checkpoint",
        )
    write_rows(out, rows)
    out.with_name("selection_history.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )
    out.with_name("direct.json").write_text(json.dumps(direct), encoding="utf-8")
    print("Verified", len(rows), "local records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("local_runs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/local_evidence.csv"))
    args = parser.parse_args()
    audit(args.local_runs, args.out)
