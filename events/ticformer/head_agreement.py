"""Cross-load alignment of balanced supervised gradients on the linear readout."""
import torch
from torch.nn import functional as F


def gradient(features, logits, target):
    classes = logits.size(1)
    counts = torch.bincount(target, minlength=classes)
    if (counts == 0).any():
        return None
    error = logits.softmax(1) - F.one_hot(target, classes).to(logits.dtype)
    weights = 1. / (classes * counts[target].to(logits.dtype))
    return (error * weights[:, None]).T @ features


def agreement(features, logits, y, domains):
    if (features.ndim != 2 or logits.shape != (len(features), 8) or
            y.shape != (len(features),) or domains.shape != y.shape or
            not len(y) or y.min() < 0 or y.max() > 6):
        raise ValueError("Expected C2 features, 2+6 logits and labels in 0..6")
    loads = domains.unique()
    if len(loads) > 2:
        raise ValueError("Expected a two-source fit")
    cosines = [None, None]
    penalties = []
    positive = y > 0
    for k, (scores, target) in enumerate(((logits[:, :2], positive.long()),
                                           (logits[:, 2:], y - 1))):
        vectors = []
        for load in loads:
            take = domains == load
            if k:
                take &= positive
            g = gradient(features[take], scores[take], target[take])
            if g is None or g.norm() <= 1e-8:
                break
            vectors.append(g.flatten())
        if len(vectors) == 2:
            cos = F.cosine_similarity(*vectors, dim=0).clamp(-1, 1)
            cosines[k] = float(cos.detach())
            penalties.append(1 - cos)
    loss = torch.stack(penalties).mean() if penalties else logits.sum() * 0
    return loss, cosines
