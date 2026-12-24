import json
import numpy as np


def matrix(y, pred, n):
    if y.ndim != 1 or y.shape != pred.shape or not all(
        np.isin(arr, range(n)).all() for arr in (y, pred)
    ):
        raise ValueError("Invalid label or prediction")
    return np.bincount(y.astype(int)*n + pred.astype(int), minlength=n*n).reshape(n,n).tolist()


def public(root, protocol, key, seed, fold):
    source = "public_plain" if protocol=="B2" or key=="tic" else "public_suite"
    path = root/"local_runs"/source/protocol/key/seed/fold
    with np.load(path/"predictions.npz") as z:
        if not np.isfinite(z["prob"]).all():
            raise ValueError("Invalid probabilities")
        return matrix(z["y"],z["prob"]>=.5,2)


def direct(root, key, seed, fold):
    model = "transformer" if key=="calibrated" else key
    path = root/"local_runs"/"c2_direct"/model/seed/fold
    cfg = json.loads((path/"config.json").read_text())
    cut = cfg["frozen_cut"] if key=="calibrated" else .5
    with np.load(path/"paired.npz") as z:
        return matrix(z["test_y"], (z["test_p"]>=cut)*z["test_kind"],7)


def ensemble(root, fold):
    from model.TIC_Former import TIC_Former
    path = root/"local_runs"/"c2_v22_combined"/fold
    scale = json.loads(path.with_suffix(".json").read_text())["scale"]
    with np.load(path.with_suffix(".npz")) as z:
        pred = TIC_Former.combine_c2(z["gaps"], z["votes"], z["lengths"], scale)
        return matrix(z["y"], pred, 7)
