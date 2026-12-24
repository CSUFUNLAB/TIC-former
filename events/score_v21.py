"""Calibrate and recount the C1 V21 three-seed run from its checkpoints."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from tic_former_c1_c2_calibrate import run, predict, metrics


def score(root):
    torch.set_num_threads(1)
    base = root / "c1_v21"
    dest = base / "calibration"
    run(root, dest, "c1_v21", ("tic",))
    rows = []
    for seed in (42, 43, 44):
        path = dest / "c1_v21/tic" / str(seed) / "all"
        cfg = json.loads((path / "selection.json").read_text())
        alpha = cfg["grid"][int(np.argmax(cfg["validation"]))]
        if alpha != cfg["alpha"]:
            raise ValueError("Wrong validation selection")
        with np.load(path / "test.npz") as z:
            logits = z["prior"] + alpha * z["residual"]
            prob, kind = predict(torch.from_numpy(logits))
            y = z["y"]
        pred = (prob >= 0.5) * kind
        cm = np.bincount((7*y + pred).astype("int64"), minlength=49).reshape(7, 7)
        values = metrics(y, prob, kind)
        denom = cm.sum(0) + cm.sum(1)
        f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(7), where=denom > 0)
        np.testing.assert_allclose(f1.mean(), values["e2e_mf1"], atol=1e-10, rtol=0)
        np.savez_compressed(path / "predictions.npz", y=y, alarm_prob=prob, type_pred=kind)
        rows.append(dict(seed=seed, fold="all", alpha=alpha, e2e_mf1=values["e2e_mf1"],
                         confusion=json.dumps(cm.tolist())))
    vals = [r["e2e_mf1"] for r in rows]
    result = dict(metric="E2E_macro_F1", mean=np.mean(vals), sample_sd=np.std(vals, ddof=1))
    for name, data in [("folds", rows), ("scores", [result])]:
        with (base / (name + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(result)
    with (base / "SHA256SUMS.txt").open("x", encoding="utf-8") as f:
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS.txt":
                print(hashlib.sha256(p.read_bytes()).hexdigest(), " ", p.relative_to(base).as_posix(), sep="", file=f)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
