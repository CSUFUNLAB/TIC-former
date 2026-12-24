"""Causal, drift-penalized pairwise evidence for C2."""
from itertools import combinations

import numpy as np
from scipy.special import softmax

PAIRS = np.array(list(combinations(range(7), 2)))
VIEWS = ("target", "service", "coupling", "power", "moment", "events",
         "radio", "medium", "quality", "timing", "mcs", "rate", "rssi",
         "change", "offsets", "shares", "shape", "dual_a", "dual_b", "swing",
         "clock_a", "clock_b", "clock_c")


def trailing(x, lengths, width=51):
    if sum(lengths) != len(x) or min(lengths) < 1 or width < 1:
        raise ValueError("Invalid recording boundaries")
    out = np.empty_like(x, dtype=np.float32)
    start = 0
    for n in lengths:
        sums = x[start:start+n].cumsum(0, dtype=float)
        sums[width:] -= sums[:-width]
        out[start:start+n] = sums / np.minimum(np.arange(1, n+1), width)[:, None]
        start += n
    return out


def prepare(views, lengths, keys=VIEWS):
    pieces = []
    for key in keys:
        x = np.arcsinh(views[key].astype(np.float32))
        if not np.isfinite(x).all():
            raise ValueError("Invalid view")
        pieces.append(trailing(x, lengths))
    return np.column_stack(pieces)


def fit(x, y, d):
    domains = np.unique(d)
    if len(domains) < 2 or len(np.unique(7*d+y)) != 7*len(domains):
        raise ValueError("Incomplete source domains")
    cells = [[x[(y == c) & (d == j)] for j in domains] for c in range(7)]
    centers = np.array([[chunk.mean(0, dtype=float) for chunk in row] for row in cells])
    noise = np.array([[chunk.var(0, dtype=float) for chunk in row] for row in cells]).mean(1)
    mu = centers.mean(1)
    drift = centers.var(1)
    scale = np.sqrt(noise.mean(0) + centers.var((0, 1))).clip(.0001)
    i, j = PAIRS.T
    delta = mu[j] - mu[i]
    mid = (mu[i] + mu[j]) / 2
    # Reject thresholds whose orientation flips between source loads.
    separation = (centers[j] - centers[i]) * np.sign(delta[:, None])
    spread = np.sqrt(noise[i]+noise[j]+4*(drift[i]+drift[j])+.08*scale**2)
    quality = separation.min(1).clip(0) / spread
    weight = quality**3
    weight /= weight.sum(1, keepdims=True).clip(1e-9)
    coef = weight * np.sign(delta) / (np.abs(delta)*.5 + .25*spread)
    return dict(coef=coef.T, bias=-(mid*coef).sum(1), scale=scale, center=mu.mean(0))


def margins(x, model):
    z = (x - model["center"]) / model["scale"]
    return (model["center"] + model["scale"]*z.clip(-4, 4)) @ model["coef"] + model["bias"]


def decide(m):
    # First six pairs compare clean against each type. Positive favors interference.
    pair = np.zeros((len(m), 6, 6))
    i, j = PAIRS[6:].T - 1
    pair[:, i, j] = m[:, 6:]
    pair[:, j, i] = -m[:, 6:]
    votes = np.tanh(2*pair).sum(1)
    prob = softmax(votes, axis=1)
    conditional = (m[:, :6]*prob).sum(1)
    return conditional, prob
