"""Source validation only: distinguish V21 packet evidence, pooling and transfer."""
import argparse
import json
from pathlib import Path

import numpy as np
from tic_former_c1_c2_prepare import LOADS, VIEWS, KEYS, features, sequence
from ticformer.c2_align import fit, score, design

KPI = ("target", "relative", "level", "power", "service", "coupling")
ALL = KEYS + tuple(k for k in KPI if k not in KEYS)


def read(root, protocol, i, part):
    if protocol not in ("C1", "C2") or part not in ("train", "val"):
        raise ValueError("Only source train/val are permitted")
    cache = "train" if protocol == "C1" else part
    data = {k: [] for k in ALL}
    sizes = []
    for c in range(7):
        n = None
        for folder, keys in VIEWS.items():
            with np.load(root/folder/f"{LOADS[i]}_{c}_{cache}.npz", allow_pickle=False) as f:
                for key in (ALL[:4] + ALL[len(KEYS):] if folder == "c2_v11" else keys):
                    x = f[key]
                    if n is None:
                        n = len(x)
                    if len(x) != n or not np.isfinite(x).all():
                        raise ValueError("Unaligned source data")
                    if protocol == "C1":
                        split = int(.8*(n+9))
                        x = x[:split-9] if part == "train" else x[split:]
                    data[key].append(x)
        sizes.append(len(data["service"][-1]))
    y = np.repeat(np.arange(7), sizes)
    return {k: np.concatenate(v) for k, v in data.items()}, y, np.full(len(y), i), sizes


def prior(z):
    gap = .65*np.minimum(z[:, 0], z[:, 2]) + .35*z[:, 1]
    return np.column_stack((gap, z[:, 6:].reshape(-1, 5, 6).mean(1)))


def student_input(x, states):
    return np.column_stack([design(x[k], states[k]) for k in KPI])


def fit_student(h, teacher, y, d):
    # Same ridge regression and class/domain weights, two alternative targets.
    cells = 7*d + y
    weights = 1 / np.bincount(cells)[cells]
    weights /= weights.sum()
    center = weights @ h
    h = h - center
    label = np.column_stack((np.where(y == 0, -1., 1.), np.eye(7)[y, 1:]))
    coeff, bias = [], []
    for cols, mask in (([0], np.ones(len(y))), (list(range(1, 7)), y > 0)):
        w = weights * mask
        if len(cols) == 1:
            w[y == 0] *= 6
        w /= w.sum()
        xbar = w @ h
        x = h - xbar
        target = np.stack((label[:, cols], teacher[:, cols]), axis=1).reshape(len(y), -1)
        zbar = w @ target
        xtw = x.T*w
        beta = np.linalg.solve(xtw@x + .14*np.eye(x.shape[1]), xtw@(target-zbar))
        coeff.append(beta.reshape(len(center), 2, -1))
        bias.append((zbar - (xbar+center)@beta).reshape(2, -1))
    return np.concatenate(coeff, axis=2), np.concatenate(bias, axis=1)


def train(samples):
    y, d = (np.concatenate([s[j] for s in samples])[::3] for j in (1, 2))
    x = {k: np.concatenate([s[0][k] for s in samples])[::3] for k in ALL}
    states = {k: fit(x[k], y, d, 700+j, False) for j, k in enumerate(ALL)}
    teacher = prior(features(x, {k: states[k] for k in KEYS}))
    return states, fit_student(student_input(x, states), teacher, y, d)


def predict(sample, model, archive, i):
    x, y, d, lengths = sample
    states, (coeff, bias) = model
    values = features(x, {k: states[k] for k in KEYS})
    hist = sequence(values, lengths)
    m = archive["d"] == i
    np.testing.assert_array_equal(archive["y"][m], y)
    np.testing.assert_allclose(archive["x"][m], hist, rtol=0, atol=1e-6)
    outputs = {"v21_now": prior(values), "v21_history": prior(hist.mean(1))}
    raw = {}
    for k in ALL:
        s = score(x[k], states[k])
        typ = s[:, 1:]
        raw[k] = np.column_stack((typ.max(1)-s[:, 0], typ-typ.mean(1, keepdims=True)))
    for name, keys in (("kpi", KPI), ("combined", ALL)):
        z = np.mean([raw[k] for k in keys], axis=0).astype("f4")
        outputs[name+"_now"] = z
        outputs[name+"_history"] = sequence(z, lengths).mean(1)
    h = student_input(x, states)
    student = (h @ coeff.reshape(len(coeff), -1)).reshape(len(h), 2, 7) + bias
    outputs["direct"], outputs["distilled"] = student.transpose(1, 0, 2)
    return {name: counts(y, z) for name, z in outputs.items()}


def counts(y, z):
    if z.shape != (len(y), 7) or not np.isfinite(z).all():
        raise ValueError("Invalid logits")
    pred = np.where(z[:, 0] >= 0, 1 + z[:, 1:].argmax(1), 0)
    return np.bincount(7*y+pred, minlength=49).reshape(7, 7)


def metrics(cm):
    t = np.asarray(cm)
    f1 = 2*t.diagonal() / (t.sum(0)+t.sum(1)).clip(1)
    return np.array([f1.mean(), t[0, 1:].sum()/t[0].sum(), t[1:, 0].sum()/t[1:].sum()])


def experiment(root, protocol):
    models, samples, validation, rows = {}, {}, {}, []
    for outer in ([None] if protocol == "C1" else range(4)):
        fold = "all" if outer is None else LOADS[outer]
        sources = tuple(i for i in range(4) if i != outer)
        with np.load(root/"v21"/protocol/fold/"val.npz") as f:
            archive = dict(f)
        folder = root/protocol if outer is None else root/protocol/("fold_"+fold)
        for key, field in (("y", "y"), ("d", "y_bg")):
            np.testing.assert_array_equal(archive[key], np.load(folder/"val_data"/("val_"+field+".npy")))
        if set(archive["d"]) != set(sources):
            raise ValueError("Invalid archive domains")
        for i in sources:
            ids = sources if outer is None else tuple(j for j in sources if j != i)
            if ids not in models:
                for j in ids:
                    if j not in samples:
                        samples[j] = read(root, protocol, j, "train")
                models[ids] = train([samples[j] for j in ids])
            if i not in validation:
                validation[i] = read(root, protocol, i, "val")
            cm = predict(validation[i], models[ids], archive, i)
            rows.append(dict(outer=outer, train=list(ids), val=i,
                             matrices={k: v.tolist() for k, v in cm.items()}))
            print(protocol, fold, LOADS[i], "archive verified", flush=True)
    return rows


def report(rows):
    for name in rows[0]["matrices"]:
        cms = np.array([r["matrices"][name] for r in rows])
        scores = np.array([metrics(t) for t in cms])
        avg = metrics(cms.sum(0)) if rows[0]["outer"] is None else scores.mean(0)
        print(f"{name:18}", " ".join(f"{s:.6f}" for s in avg))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("local_data"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    results = {}
    for protocol in ("C1", "C2"):
        results[protocol] = experiment(args.root, protocol)
        report(results[protocol])
    with args.out.open("x", encoding="ascii") as f:
        json.dump(results, f, separators=(",", ":"), allow_nan=False)
