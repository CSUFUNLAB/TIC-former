"""Smooth worst-group ordering of source alarm scores."""
import torch
from torch.nn.functional import softplus


def loss(logits,y,d):
    if (logits.shape!=(len(y),8) or y.shape!=(len(logits),) or d.shape!=y.shape
            or y.dtype!=torch.long or d.dtype!=torch.long
            or not ((y>=0)&(y<=6)&(d>=0)&(d<4)).all()):
        raise ValueError("Expected raw logits with seven labels and four possible loads")
    score = logits[:,1]-logits[:,0]
    clean,pos = y==0,y>0
    if not clean.any() or not pos.any():
        return score.sum()*0,0,0
    groups = ((d[clean,None]*4+d[pos])*6+y[pos]-1).flatten()
    losses = softplus(score[clean,None]-score[pos]).flatten()
    hits = torch.bincount(groups,minlength=96)
    sums = logits.new_zeros(96).scatter_add(0,groups,losses)
    risks = sums[hits>0]/hits[hits>0]
    smooth = (torch.logsumexp(4*risks,0)-risks.new_tensor(len(risks)).log())/4
    return smooth,len(risks),len(groups)
