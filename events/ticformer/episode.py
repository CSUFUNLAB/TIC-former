"""Task-specific transfer losses. Nothing is fitted at inference."""
import torch
from torch.nn import functional as F


def balanced(labels, classes, dtype):
    freq = torch.bincount(labels, minlength=classes)
    if not (freq>0).all():
        return None
    return 1/(classes*freq[labels].to(dtype))


def transfer(s, ys, q, yq, classes):
    """Differentiable class-balanced ridge; support determines all coefficients."""
    w = balanced(ys,classes,s.dtype)
    v = balanced(yq,classes,q.dtype)
    if w is None or v is None:
        return None
    center = w @ s
    x = s-center
    xt = x.T*w
    cov = xt @ x
    ridge = (0.1*cov.trace()).clamp_min(1e-6)
    eye = torch.eye(cov.shape[0],device=s.device,dtype=s.dtype)
    target = F.one_hot(ys,classes).to(s.dtype)-1/classes
    theta = torch.linalg.solve(cov+ridge*eye,xt @ target)
    err = (q-center) @ theta + 1/classes - F.one_hot(yq,classes).to(q.dtype)
    return v @ err.square().sum(1)/(1-1/classes)


def episode(z, labels, domains):
    if (z.ndim!=2 or labels.shape!=(len(z),) or labels.shape!=domains.shape
            or labels.dtype!=torch.long or domains.dtype!=torch.long
            or (labels<0).any() or (labels>6).any() or (domains<0).any() or (domains>3).any()):
        raise ValueError("Expected fused vectors, labels 0..6 and source loads 0..3")
    unit = F.normalize(z,dim=1)
    jam = labels>0
    terms = [[],[]]
    for load in domains.unique():
        query = domains==load
        for stage,(active,y,k) in enumerate(((torch.ones_like(jam),jam.long(),2),(jam,labels-1,6))):
            s,q = active & ~query,active & query
            loss = transfer(unit[s],y[s],unit[q],y[q],k)
            if loss is not None:
                terms[stage].append(loss)
    zero = z.sum()*0
    penalty = sum(torch.stack(t).mean() if t else zero for t in terms)
    return penalty,[len(t) for t in terms]
