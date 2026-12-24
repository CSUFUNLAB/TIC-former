"""Strictly trailing evidence aggregation with source-only prototype calibration."""
import numpy as np
from scipy.special import expit,softmax,logsumexp
from ticformer.c2_align import design
from ticformer.c2_gate import simplex_ensemble
from ticformer.c2_contrast import select_cut

STEPS=("baseline","prototype","conditional","history","full")


def raw_scores(x,p):
    h=design(x,p)
    det=h@p["det_w"]+p["det_b"]
    typ=h@p["type_w"]+p["type_b"]
    prototype=(h@p["proto_w"]+p["proto_b"]).reshape(len(x),-1,7)
    # Soft nearest-source discriminant: compare a mixture of clean centers
    # against the strongest alternative mixture, using a shared metric.
    pooled=logsumexp(prototype,axis=1)
    return np.column_stack([det[:,1:].max(1)-det[:,0],typ,
                            pooled[:,1:].max(1)-pooled[:,0],pooled[:,1:]])


def smooth(x,lengths):
    if sum(lengths)!=len(x) or min(lengths)<1:
        raise ValueError("Invalid stream boundaries")
    out=np.empty_like(x,dtype=float)
    start=0
    for n in lengths:
        z=x[start:start+n]
        prefix=np.cumsum(z,axis=0,dtype=float)
        result=.20*z
        for width,weight in [(11,.30),(51,.50)]:
            sums=prefix.copy()
            sums[width:]-=prefix[:-width]
            count=np.minimum(np.arange(1,n+1),width)
            result+=weight*sums/count.reshape((n,)+(1,)*(z.ndim-1))
        out[start:start+n]=result
        start+=n
    return out


def evidence(bank,prototype):
    if prototype:
        bank=np.concatenate([bank[:,:,:7],bank[:,:,7:]],axis=1)
    else:
        bank=bank[:,:,:7]
    return expit(bank[:,:,0]),softmax(bank[:,:,1:],axis=2)


def combine(a,t,cfg):
    alarm=a@cfg["alarm_w"]
    kind=np.einsum("nvc,vc->nc",t,np.asarray(cfg["type_w"]))
    return alarm,kind


def calibrate(bank,y,d,tag):
    if not np.isfinite(bank).all() or len(np.unique(d))!=3 or len(np.unique(d*7+y))!=21:
        raise ValueError("Incomplete inner folds")
    a,t=evidence(bank,tag not in ("baseline","history"))
    jam=y>0
    cell=7*d+y
    weight=1/np.bincount(cell)[cell]
    wa=simplex_ensemble(a,jam.astype(float),weight*np.where(jam,1.,6.))
    targets=np.eye(6)[y[jam]-1]
    wt=simplex_ensemble(t[jam].transpose(0,2,1).reshape(-1,t.shape[1]),
                        targets.ravel(),np.repeat(weight[jam],6))
    w=np.tile(wt[:,None],(1,6))
    if tag in ("conditional","full"):
        # All six types learn separate view weights on the held source loads.
        # Shrink toward the global weights to avoid fitting one noisy cell.
        for c in range(6):
            labels=targets[:,c]
            balance=weight[jam]*(1+4*labels)
            local=simplex_ensemble(t[jam,:,c],labels,balance)
            w[:,c]=.45*wt+.55*local
    cfg=dict(alarm_w=wa.tolist(),type_w=w.tolist())
    prob,kind=combine(a,t,cfg)
    cfg.update(select_cut(prob,kind,y,d))
    return cfg


def apply(bank,cfg,tag):
    a,t=evidence(bank,tag not in ("baseline","history"))
    prob,kind=combine(a,t,cfg)
    return prob-cfg["cut"],kind


def block_order(n,seed,width=25):
    # Ignore labels and trace IDs. Shuffle contiguous score blocks, not raw
    # frames: this tests only memory carry-over, not realistic transitions.
    blocks=[np.arange(i,min(i+width,n)) for i in range(0,n,width)]
    order=np.random.default_rng(seed).permutation(len(blocks))
    return np.concatenate([blocks[j] for j in order])
