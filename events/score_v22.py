"""Validate and score three independently fitted V22 ensembles."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
import tic_former_c2_gate as gate
from fit_v22 import GROUPS


def score(root):
    groups = json.loads((root / "groups.json").read_text())
    if groups != list(map(list, GROUPS)):
        raise ValueError("Unexpected seed groups")
    a = gate.paths(root, Path("local_data"))
    output = root / "results"
    output.mkdir(exist_ok=False)
    rows = []
    for i, seeds in enumerate(groups, 1):
        gate.SEEDS = tuple(seeds)
        for fold in gate.LOADS:
            dst = output / str(i) / fold
            dst.mkdir(parents=True)
            vg, _, vn, vy, vd = gate.replay(a, fold, "val")
            scale, tests = gate.calibrate(vg, vn, vy, vd)
            (dst / "selection.json").write_text(json.dumps(
                dict(seeds=seeds, scale=scale, tests=tests, fold=fold), indent=2))
            gaps, votes, n, y, d = gate.replay(a, fold, "test")
            if set(d) != {gate.LOADS.index(fold)} or set(d).intersection(vd):
                raise ValueError("Wrong held load")
            kind = votes.mean(0).argmax(1) + 1
            alarm = gate.combined(gaps, n, scale)
            file = dst / "predictions.npz"
            np.savez_compressed(file, y=y, domain=d, lengths=n, gaps=gaps,
                                votes=votes, kind=kind, combined=alarm)
            metrics = gate.score(y, alarm, kind)
            with np.load(file, allow_pickle=False) as z:
                flag = gate.combined(z["gaps"], z["lengths"], scale)
                labels = flag * (1 + z["votes"].mean(0).argmax(1))
                np.testing.assert_array_equal(labels, alarm * kind)
                cm = confusion_matrix(z["y"], labels, labels=range(7))
                value = f1_score(z["y"], labels, labels=range(7), average="macro")
                np.testing.assert_allclose(value, metrics["e2e_mf1"], atol=1e-10, rtol=0)
            rows.append(dict(group=i, fold=fold, scale=scale, **metrics, confusion=json.dumps(cm.tolist())))
            print(i, fold, value, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(output / "folds.csv", index=False)
    grouped = df.groupby("group")[["e2e_mf1", "type_mf1", "alarm_f1", "far", "fnr"]].mean()
    grouped.to_csv(output / "by_group.csv")
    summary = grouped.agg(["mean", "std"]).T
    summary.to_csv(output / "scores.csv")
    print(summary.to_string())
    with (root / "SHA256SUMS.txt").open("x", encoding="utf-8") as log:
        for f in sorted(root.rglob("*")):
            if f.is_file() and f.name != "SHA256SUMS.txt":
                print(hashlib.sha256(f.read_bytes()).hexdigest(), " ", f.relative_to(root).as_posix(), sep="", file=log)


if __name__ == "__main__":
    score(Path(sys.argv[1]))
