"""Linear two-sample loss on the encoder output, with no diagonal terms."""
import torch
from torch.nn import functional as F


def alignment(features, labels, loads):
    if (features.ndim!=2 or labels.shape!=loads.shape or labels.shape!=(len(features),)
            or (labels<0).any() or (labels>6).any() or (loads<0).any() or (loads>3).any()):
        raise ValueError("Expected class IDs 0..6 and training loads 0..3")
    z = F.normalize(features, dim=1)
    cells = F.one_hot(4*labels+loads,28).to(z.dtype).T
    n = cells.sum(1).view(7,4)
    sums = (cells @ z).view(7,4,z.shape[1])
    diagonal = (cells @ z.square().sum(1)).view(7,4)
    within = (sums.square().sum(2)-diagonal)/(n*(n-1)).clamp_min(1)
    means = sums/n.clamp_min(1).unsqueeze(-1)
    a,b = torch.triu_indices(4,4,offset=1,device=z.device)
    keep = (n[:,a]>=2) & (n[:,b]>=2)
    delta = within[:,a]+within[:,b]-2*(means[:,a]*means[:,b]).sum(2)
    return delta[keep].sum()/keep.sum().clamp_min(1)
