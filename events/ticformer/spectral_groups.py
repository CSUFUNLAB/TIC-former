"""Training-only grouping of six interference logits by the configured profiles."""
import torch


# Type1 through Type6, in MHz. Offset is absolute relative to channel 1.
BANDWIDTH = (20,10,2,10,10,20)
OFFSET = (0,0,0,5,5,25)


def spectral_loss(logits, y):
    if logits.shape!=(len(y),8) or y.ndim!=1 or (y<0).any() or (y>6).any():
        raise ValueError("Expected joint alarm/type logits and labels 0..6")
    jam = y>0
    if not jam.any():
        return logits.sum()*0
    z = logits[jam,2:]
    target = y[jam]-1
    total = z.logsumexp(dim=1)
    losses = []
    for groups in (BANDWIDTH,OFFSET):
        code = y.new_tensor(groups)
        same = code[None,:]==code[target,None]
        losses.append(total-z.masked_fill(~same,-torch.inf).logsumexp(dim=1))
    return torch.stack(losses).mean()
