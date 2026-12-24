"""Evaluate all frozen C2 validation choices together."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from train import FOLDS, data, evaluate
from model.TIC_Former import TIC_Former


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    records = json.loads((a.out / "validation.json").read_text())
    if [(r["fold"],r["seed"]) for r in records] != [(f,s) for f in FOLDS for s in (42,43,44)]:
        raise ValueError("Incomplete C2 selection")
    scores = []
    counts = {}
    for fold in FOLDS:
        val = data(a.data, fold, "val")
        models = []
        for r in records:
            if r["fold"] != fold:
                continue
            net = TIC_Former.for_protocol("C2")
            file = a.out / fold / str(r["seed"]) / "best.pth"
            net.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
            score, _ = evaluate(net, val)
            if abs(score-max(r["history"])) > 1e-10:
                raise ValueError("Validation replay mismatch")
            models.append((str(r["seed"]),net))
        test = data(a.data, fold, "test")
        for seed, net in models:
            score, cm = evaluate(net, test)
            scores.append(score)
            counts.setdefault(seed, {})[fold] = cm
        print(fold, np.round(scores[-3:], 6), "mean", np.mean(scores[-3:]))
    print("C2 E2E macro-F1", np.mean(scores))
    with (a.out / "test.json").open("x") as f:
        json.dump(counts, f)


if __name__ == "__main__":
    main()
