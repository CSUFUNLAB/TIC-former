"""Training-only cross-load class prototypes for a joint alarm/type encoder."""
from math import log

import torch
from torch.nn import functional as F


def other_load_scores(z, y, d):
    """For each query, compare with class centers excluding its entire load."""
    unit = F.normalize(z, dim=1)
    membership = F.one_hot(y, 7).to(z.dtype)
    # B x B weights for computing one prototype dictionary per query.
    donors = (d[:,None] != d[None,:]).to(z.dtype)
    available = (donors @ membership > 0).all(1)
    if not available.any():
        return unit.new_empty((0,7)), available
    weighted = membership[:,:,None] * unit[:,None,:]
    centers = (donors[available] @ weighted.flatten(1)).reshape(-1,7,z.size(1))
    scores = (unit[available,None,:] * F.normalize(centers,dim=-1)).sum(-1) / .07
    return scores, available


def prototype_loss(z, y, d):
    scores, valid = other_load_scores(z,y,d)
    if not valid.any():
        return z.sum()*0
    target = y[valid]
    jam = target > 0
    # Average evidence across types before comparing with the clean center.
    alarm = torch.stack((scores[:,0],scores[:,1:].logsumexp(1)-log(6)),dim=1)
    weights = z.new_tensor([6.,1.])
    binary = F.cross_entropy(alarm,jam.long(),weight=weights)
    if not jam.any():
        return binary
    return (binary + F.cross_entropy(scores[jam,1:],target[jam]-1)) / 2
