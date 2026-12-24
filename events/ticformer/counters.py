"""Optional RAW37 transformation for binary JamShield experiments."""
import numpy as np


def closest(x, centers):
    distances = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
    return distances.argmin(axis=1)


def fit_counters(x, y, k=32):
    """Fit normal operating points from training windows, not individual test rows."""
    if x.shape[-1] != 37 or (y == 0).sum() < k:
        raise ValueError("RAW37 and enough normal training windows are required")
    normal = x[y == 0, :, :19].astype(np.float64)
    means = normal.mean(axis=1)
    # Deterministic farthest-first initialization followed by Lloyd iterations.
    centers = [means.mean(axis=0)]
    nearest = np.full(len(means), np.inf)
    for _ in range(k - 1):
        nearest = np.minimum(nearest, ((means - centers[-1]) ** 2).sum(axis=1))
        centers.append(means[nearest.argmax()])
    centers = np.stack(centers)
    for _ in range(15):
        ids = closest(means, centers)
        for i in np.unique(ids):
            centers[i] = means[ids == i].mean(axis=0)
    residual = np.abs(normal - centers[closest(means, centers), None])
    scale = np.maximum(np.median(residual, axis=(0, 1)), 1e-4)
    logdev = np.log1p(residual / scale)
    return dict(centers=centers, scale=scale, offset=logdev.mean(axis=(0, 1)),
                spread=logdev.std(axis=(0, 1)).clip(min=.5))


def transform(data, stats):
    x, y, domain = data
    out = x.copy()
    if x.shape[-1] != 37:
        raise ValueError("Counter normalization requires RAW37")
    counters = x[:, :, :19].astype(np.float64)
    centers = stats["centers"]
    ids = closest(counters.mean(axis=1), centers)
    deviation = np.log1p(np.abs(counters - centers[ids, None]) / stats["scale"])
    out[:, :, :19] = ((deviation - stats["offset"]) / stats["spread"]).clip(-6, 6)
    return out, y, domain
