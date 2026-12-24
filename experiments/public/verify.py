"""Check a fresh run using its per-sample predictions, not published scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from train import FOLDS, NAMES, SEEDS


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def check(data_root, run, protocol, method, seed, fold):
    path = run/method/str(seed)/fold
    cfg = read(path/"config.json")
    if [cfg[k] for k in ("protocol","method","seed","fold")] != [protocol,method,seed,fold]:
        raise ValueError(f"Misidentified fit at {path}")
    meta = read(path/"selection.json")
    if method != "jamshield":
        history = meta["history"]
        loss = meta["training_loss"]
        if (len(history)!=len(loss) or not 1<=len(history)<=12 or
                not np.isfinite(history+loss).all() or min(loss)<0 or
                meta["metric"]!=("macro_f1" if protocol=="B2" else "f1")):
            raise ValueError(f"Invalid fit history at {path}")
        end = 12
        for length in range(1,len(history)+1):
            if length-1-int(np.argmax(history[:length]))>=4:
                end = length
                break
        if len(history)!=end or meta["epoch"]!=int(np.argmax(history))+1:
            raise ValueError(f"Wrong early stopping at {path}")
        weight = path/"best.pth"
    else:
        choice = max(meta["candidates"], key=lambda k: (
            meta["candidates"][k]["eligible"],meta["candidates"][k]["f1"]))
        if choice!=meta["choice"] or seed!=meta["seed"]:
            raise ValueError(f"Wrong offline selection at {path}")
        weight = path/("lstm.pth" if choice=="lstm" else "chosen.joblib")
    data = data_root/protocol
    if fold!="all":
        data /= "fold_"+fold
    y = np.load(data/"test_data/test_y.npy",allow_pickle=False)
    with np.load(path/"predictions.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["y"],y)
        p = z["prob"]
    if y.ndim!=1 or p.shape!=y.shape or set(y)!={0,1} or not ((p>=0)&(p<=1)).all():
        raise ValueError(path)
    cm = np.bincount(2*y+(p>=.5),minlength=4).reshape(2,2)
    np.testing.assert_array_equal(cm, read(path/"confusion.json"))
    tn,fp,fn,tp = cm.ravel()
    pos = 2*tp/(2*tp+fp+fn)
    neg = 2*tn/(2*tn+fp+fn)
    value = (pos+neg)/2 if protocol=="B2" else pos
    return dict(seed=seed,fold=fold,cm=cm.tolist(),value=float(value),selected=meta.get("epoch",meta.get("choice")),
                sha256=hashlib.sha256(weight.read_bytes()).hexdigest())


def verify(data, run, protocol):
    with (run/"scores.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    methods = {name: key for key, name in NAMES.items()}
    seen = set()
    output = {}
    for row in rows:
        method = methods[row["method"]]
        if method in seen or row["source"] != "fresh_train":
            raise ValueError("Expected one fresh training result per method")
        seen.add(method)
        runs = [check(data, run, protocol, method, s, f) for s in SEEDS for f in FOLDS[protocol]]
        scores = [mean(r["value"] for r in runs if r["seed"] == s) for s in SEEDS]
        fields = [f"seed{s}" for s in SEEDS] + ["mean", "sample_sd"]
        np.testing.assert_allclose([float(row[k]) for k in fields],
                                   [*scores, mean(scores), stdev(scores)], atol=1e-12, rtol=0)
        output[method] = runs
        print(protocol, row["method"], len(runs), "fits", f"{mean(scores):.6f}")
    actual = {path.parent.parent.parent.name for path in run.glob("*/*/*/config.json")}
    if not seen or actual != seen:
        raise ValueError("Score table and trained methods disagree")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=FOLDS)
    p.add_argument("run", type=Path, help="Training output directory containing scores.csv")
    p.add_argument("--data", type=Path, default=Path("local_data"))
    p.add_argument("--save", type=Path, help="New JSON file with fold-level checks")
    args = p.parse_args()
    results = verify(args.data, args.run, args.protocol)
    if args.save:
        with args.save.open("x", encoding="utf-8") as fp:
            json.dump(results, fp, indent=2, allow_nan=False)
