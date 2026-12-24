"""Recompute F1 from each confusion matrix before pooling the scores."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import mean


def score(cm, positive=False):
    n = len(cm)
    if n not in (2, 7) or any(len(row)!=n for row in cm):
        raise ValueError("Unexpected confusion matrix")
    if any(type(x) is not int or x<0 for row in cm for x in row):
        raise ValueError("Invalid counts")
    f1 = []
    for i,row in enumerate(cm):
        den = sum(row) + sum(r[i] for r in cm)
        f1.append(2*row[i]/den if den else 0.)
    return f1[1] if positive else mean(f1)


def run_public(script, replay):
    """Route both public entry points to a new training run by default."""
    import subprocess
    import sys
    if "--recount" in sys.argv[1:]:
        sys.argv.remove("--recount")
        return report(script, replay)
    protocol = Path(script).resolve().parent.name
    trainer = Path(__file__).resolve().parents[1]/"public"/"train.py"
    raise SystemExit(subprocess.call([sys.executable, str(trainer), protocol, *sys.argv[1:]]))


def report(script, replay, configure=None):
    base = Path(script).resolve().parent
    protocol = base.name
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, help="Trusted local replay workspace")
    p.add_argument("--out", type=Path, default=base.parents[1]/"results")
    if configure:
        a, filename, suffix, replay = configure(p)
    else:
        a, filename, suffix = p.parse_args(), "counts.json", ""
    dataset = base / filename
    methods = json.loads(dataset.read_text(encoding="utf-8"))
    table = []
    for key, record in methods.items():
        per_seed = []
        for seed, folds in record["counts"].items():
            values = []
            for fold, expected in folds.items():
                cm = expected
                if a.workspace:
                    cm = replay(a.workspace.resolve(),key,seed,fold)
                    if cm != expected:
                        raise ValueError(f"Replay mismatch: {protocol}/{key}/{seed}/{fold}")
                values.append(score(cm, protocol in ("A","B1")))
            per_seed.append(mean(values))
        actual = mean(per_seed)
        ref = record["paper"]
        table.append([record["name"],f"{ref:.3f}",f"{actual:.6f}",f"{abs(actual-ref):.6f}"])
    mode = "replay" if a.workspace else "counts"
    path = a.out/(protocol+suffix)/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if protocol == "C1" and suffix != "_legacy":
        table.sort(key=lambda row: -float(row[2]))
    path.mkdir(parents=True)
    with (path/"scores.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method","paper_reference","measured","absolute_gap","source"])
        for row in table:
            print(" | ".join(row))
            writer.writerow([*row,mode])
    print(mode, path)
