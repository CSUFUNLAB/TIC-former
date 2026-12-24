"""Offline JamShield-style validation selection, not AutoCM online switching."""
import argparse
import ast
import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
from ticformer.metrics import f1_score, recall_score


THRESHOLDS = dict(knn=.91, tree=.925, lstm=.905, svm=.90, mlp=.915, rf=.91)


def columns(raw_names=None):
    source = Path(__file__).parent / "historical/test_data/data_pre_jamshield.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    lists = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id in ("RAW37_FEATURES", "MI20_FEATURES")}
    if raw_names is not None and list(raw_names) != lists["RAW37_FEATURES"]:
        raise ValueError("Unexpected RAW37 column order")
    return [lists["RAW37_FEATURES"].index(k) for k in lists["MI20_FEATURES"]]


def arrays(root, split):
    path = root / (split + "_data")
    x = np.load(path / (split + "_X.npy"))[:, :, columns()]
    y = np.load(path / (split + "_y.npy"))
    if x.shape != (len(y), 10, 20) or not np.isfinite(x).all():
        raise ValueError(path)
    return np.ascontiguousarray(x, dtype=np.float32), y.astype(np.int64)


def recurrent(path, seed, x, y, val, labels, data, replay=False):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = nn.ModuleList([nn.LSTM(20, 50, 2, batch_first=True), nn.Linear(50, 2)])

    def logits(t):
        return model[1](model[0](t)[0][:, -1])

    @torch.inference_mode()
    def probs(a):
        return torch.cat([logits(t).softmax(1)[:, 1] for t in torch.from_numpy(a).split(128)]).numpy()

    if replay:
        model.load_state_dict(torch.load(path / "lstm.pth", weights_only=True, map_location="cpu"))
        model.eval()
        with np.load(path / "lstm.npz") as saved:
            for key, features in [("val", val), ("test", arrays(data, "test")[0])]:
                p = probs(features)
                np.testing.assert_allclose(p, saved[key], rtol=0, atol=1e-6)
                np.testing.assert_array_equal(p>=.5, saved[key]>=.5)
        return
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    best = -1
    for epoch in range(12):
        model.train()
        for ids in torch.randperm(len(y)).split(128):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(logits(tx[ids]), ty[ids]).backward()
            opt.step()
        model.eval()
        score = f1_score(labels, (probs(val) >= .5).astype(int))
        if score > best:
            best = score
            torch.save(model.state_dict(), path / "lstm.pth")
    model.load_state_dict(torch.load(path / "lstm.pth", weights_only=True, map_location="cpu"))
    np.savez(path / "lstm.npz", val=probs(val), test=probs(arrays(data, "test")[0]))


def classifiers(seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    return dict(
        knn=KNeighborsClassifier(10, weights="distance", metric="euclidean"),
        tree=DecisionTreeClassifier(max_depth=15, min_samples_split=10, criterion="entropy", random_state=seed),
        svm=SVC(kernel="rbf", C=1., gamma="scale"),
        mlp=MLPClassifier((100, 50, 25), learning_rate_init=.01, batch_size=128,
                          max_iter=100, random_state=seed),
        rf=RandomForestClassifier(n_estimators=150, max_depth=20, min_samples_split=5, random_state=seed))


def offline(path, seed, x, y, val, labels, data):
    import joblib
    candidates = classifiers(seed)
    scores = {}
    for key in THRESHOLDS:
        if key == "lstm":
            with np.load(path / "lstm.npz") as z:
                pred = (z["val"] >= .5).astype(int)
        else:
            clf = candidates[key].fit(x.reshape(len(x), -1), y)
            pred = clf.predict(val.reshape(len(val), -1))
        recall = recall_score(labels, pred)
        scores[key] = dict(f1=f1_score(labels, pred), recall=recall, eligible=recall >= THRESHOLDS[key])
    choice = max(scores, key=lambda k: (scores[k]["eligible"], scores[k]["f1"]))
    with (path / "selection.json").open("x") as f:
        json.dump(dict(method="offline validation", seed=seed, choice=choice, candidates=scores), f, indent=2)
    test, yt = arrays(data, "test")
    if choice == "lstm":
        with np.load(path / "lstm.npz") as z:
            prob = z["test"]
    else:
        joblib.dump(candidates[choice], path / "chosen.joblib")
        prob = candidates[choice].predict(test.reshape(len(test), -1)).astype(float)
    np.savez_compressed(path / "predictions.npz", y=yt, prob=prob)
    print(seed, choice, f1_score(yt, (prob >= .5).astype(int)), flush=True)


def verify_selected(path, seed, data):
    """Replay only locally fitted, trusted estimator files, not third-party pickles."""
    import joblib
    record = json.loads((path / "selection.json").read_text())
    scores = record["candidates"]
    if record["seed"] != seed or set(scores) != set(THRESHOLDS):
        raise ValueError(path)
    choice = max(THRESHOLDS, key=lambda k: (scores[k]["recall"] >= THRESHOLDS[k], scores[k]["f1"]))
    if choice != record["choice"]:
        raise ValueError("Validation choice mismatch")
    clf = None if choice == "lstm" else joblib.load(path / "chosen.joblib")
    for part in ("val", "test"):
        x,y = arrays(data,part)
        if clf is None:
            with np.load(path / "lstm.npz") as z:
                prob = z[part]
        else:
            prob = clf.predict(x.reshape(len(x),-1)).astype(float)
        if part == "val":
            pred = (prob >= .5).astype(int)
            np.testing.assert_allclose([f1_score(y,pred),recall_score(y,pred)],
                                       [scores[choice]["f1"],scores[choice]["recall"]],rtol=0,atol=1e-10)
        else:
            with np.load(path / "predictions.npz") as z:
                np.testing.assert_array_equal(z["y"],y)
                np.testing.assert_array_equal(z["prob"],prob)
    print(seed,choice,"selected model verified",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lstm", "offline"))
    parser.add_argument("--replay", action="store_true", help="Only use with your own trusted local checkpoints")
    parser.add_argument("--data", type=Path, default=Path("local_data/A"))
    parser.add_argument("--runs", type=Path, default=Path("local_runs/public_suite/A/jamshield"))
    parser.add_argument("--seed", type=int, choices=(42,43,44))
    args = parser.parse_args()
    for seed in ((args.seed,) if args.seed else (42, 43, 44)):
        path = args.runs / str(seed) / "all"
        if args.replay:
            if args.stage == "offline":
                verify_selected(path, seed, args.data)
            else:
                recurrent(path, seed, None, None, *arrays(args.data, "val"), args.data, replay=True)
            continue
        path.mkdir(parents=True, exist_ok=args.stage == "offline")
        fn = recurrent if args.stage == "lstm" else offline
        fn(path, seed, *arrays(args.data, "train"), *arrays(args.data, "val"), args.data)
