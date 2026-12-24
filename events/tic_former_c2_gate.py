"""Causal alarm confirmation on frozen V17 features. No target calibration."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from c2_fusion import LOADS, KEYS, configs, event_scores, infer, load, main_data, score_bank
from c2_history import read
from verify_c2_type import score

SEEDS = (42, 43, 44)


def paths(root, data):
    return SimpleNamespace(base=root/"moment_models", models=root/"profile_models",
                           consensus=root/"consensus_models", runs=root/"event_models",
                           events=data/"c2_v17", cache=data/"c2_v11", extra=data/"c2_v15",
                           profile=data/"c2_v16", kpi_only=False)


def replay(a, fold, part):
    domains = [fold] if part == "test" else [k for k in LOADS if k != fold]
    n = []
    x, y, d = load(a.events, domains, part, KEYS, n)
    features, yo, do, no = main_data(a, domains, part)
    for u, v in ((y, yo), (d, do), (n, no)):
        np.testing.assert_array_equal(u, v)
    if part == "val":
        old, yo, do, no = read(a, domains, part)
        for u, v in ((y, yo), (d, do), (n, no)):
            np.testing.assert_array_equal(u, v)
        features.update(old)
        if LOADS.index(fold) in d:
            raise ValueError("Held domain entered calibration")
    gaps, votes = [], []
    for seed in SEEDS:
        sub = Path(str(seed))/fold
        raw = score_bank(features, a.base/sub, a.models/sub)
        extra = event_scores(x, a.runs/sub)
        g, v = infer(raw, extra, n, *configs(a, sub), "rare")["fusion"]
        gaps.append(g)
        votes.append(v)
    return np.stack(gaps), np.stack(votes), np.asarray(n), y, d


def confirm(gap, lengths, steps=10):
    """Require sustained positive evidence; release immediately. No startup padding."""
    if min(lengths) < 1 or sum(lengths) != len(gap) or steps < 1 or not np.isfinite(gap).all():
        raise ValueError("Bad stream")
    out = np.empty(len(gap), bool)
    for b, e in zip(np.r_[0, np.cumsum(lengths)[:-1]], np.cumsum(lengths)):
        t = np.arange(e-b)
        last_clear = np.maximum.accumulate(np.where(gap[b:e] < 0, t, -steps))
        out[b:e] = t-last_clear >= steps
    return out


def uncertainty(gaps, lengths):
    # 51 scores span 10 seconds between window endpoints, at 0.2 s stride.
    g = gaps.mean(0)
    var = np.empty(len(g))
    for b, e in zip(np.r_[0, np.cumsum(lengths)[:-1]], np.cumsum(lengths)):
        x = g[b:e].astype(float)
        r = np.arange(1, 1+len(x))
        l = np.maximum(0, r-51)
        def avg(z):
            p = np.r_[0., z.cumsum()]
            return (p[r]-p[l])/(r-l)
        var[b:e] = np.maximum(0, avg(x*x)-avg(x)**2)
    return np.sqrt(var + gaps.var(0))


def debounce(gap, lengths):
    """Use 10 positive steps to re-arm and 3 negative steps to clear a live alarm."""
    on, off = confirm(gap, lengths), confirm(np.where(gap < 0, 1, -1), lengths, 3)
    out = np.empty(len(gap), bool)
    for b, e in zip(np.r_[0, np.cumsum(lengths)[:-1]], np.cumsum(lengths)):
        t = np.arange(e-b)
        up = np.maximum.accumulate(np.where(on[b:e], t, -1))
        down = np.maximum.accumulate(np.where(off[b:e], t, -1))
        out[b:e] = up > down
    return out


def combined(gaps, lengths, scale, hold=False):
    if not np.isfinite(scale) or scale < 0 or not np.isfinite(gaps).all():
        raise ValueError("Invalid alarm settings")
    gate = debounce if hold else confirm
    return gate(gaps.mean(0)-scale*uncertainty(gaps, lengths), lengths)


def calibrate(gaps, n, y, d):
    g, u = gaps.mean(0), uncertainty(gaps, n)
    tests = []
    for scale in (0., .25, .5, 1.):
        alarms = g >= scale*u
        rates = []
        for dom in np.unique(d):
            ok, jam = (d==dom)&(y==0), (d==dom)&(y>0)
            rates.append([alarms[ok].mean(), 1-alarms[jam].mean()])
        far, fnr = np.asarray(rates).T
        if not tests:
            initial = fnr
        tests.append(dict(scale=scale, far=far.tolist(), fnr=fnr.tolist(),
                          eligible=bool(np.all(fnr <= initial+.01)),
                          cost=float((far+fnr).mean())))
    return min((t for t in tests if t["eligible"]), key=lambda t:t["cost"])["scale"], tests


def run(root, data, output):
    output.mkdir(parents=True, exist_ok=False)
    a = paths(root, data)
    ref = pd.read_csv(root/"reference/by_load.csv").query(
        "model=='ensemble' and duration=='rare' and variant=='fusion'").set_index("fold")
    rows = []
    for fold in LOADS:
        vg, _, vn, vy, vd = replay(a, fold, "val")
        scale, tests = calibrate(vg, vn, vy, vd)
        (output/(fold+".json")).write_text(json.dumps(dict(scale=scale, tests=tests,
            domains=[LOADS[k] for k in np.unique(vd)]), indent=2))
        gaps, votes, n, y, d = replay(a, fold, "test")
        g, kind = gaps.mean(0), votes.mean(0).argmax(1)+1
        u = uncertainty(gaps, n)
        alarms = dict(v17=g>=0, confirm10=confirm(g, n), source=g>=scale*u,
                      uncertainty=g>=u, combined=combined(gaps, n, scale))
        for label, flag in alarms.items():
            metrics = score(y, flag, kind)
            if label == "v17":
                for k, field in zip(("far","fnr","e2e_mf1","type_mf1"),("far","fnr","e2e","type_f1")):
                    np.testing.assert_allclose(metrics[k], ref.loc[fold,field], atol=1e-10, rtol=0)
            if (flag & (g<0)).any():
                raise ValueError("Unexpected new alarm")
            rows.append(dict(fold=fold, method=label, **metrics))
        np.savez_compressed(output/(fold+".npz"), y=y, domain=d, lengths=n, gaps=gaps,
                            votes=votes, kind=kind, **alarms)
        print(fold, "source scale", scale, flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(output/"by_load.csv", index=False)
    means = scores.groupby("method")[["far","fnr","alarm_f1","type_mf1","e2e_mf1"]].mean()
    means.to_csv(output/"summary.csv")
    print(means.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("local_runs/TICFormer_C2_v17"))
    p.add_argument("--data", type=Path, default=Path("local_data"))
    p.add_argument("--out", type=Path, default=Path("local_runs/c2_v22_combined"))
    args = p.parse_args()
    run(args.root, args.data, args.out)
