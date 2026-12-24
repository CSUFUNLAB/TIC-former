"""Seven-way discriminants and source-only detector calibration for C2."""
import numpy as np


def embed(x,p):
    z=np.tanh((np.arcsinh(x.astype(float))-p["center"])*p["scale"])
    return np.column_stack((z,np.cos(z@p["proj"]+p["phase"])*.5))


def fit(x,y,d,seed):
    if not np.isfinite(x).all() or not np.isin(y,range(7)).all():
        raise ValueError("Invalid features or class IDs")
    domains=np.unique(d)
    if len(domains)<2 or len(np.unique(d*7+y))!=len(domains)*7:
        raise ValueError("Incomplete class-load grid")
    raw=np.arcsinh(x.astype(float))
    rng=np.random.default_rng(seed)
    p=dict(center=raw.mean(0),scale=.8/raw.std(0).clip(.001),
           proj=rng.normal(size=(x.shape[1],96))*1.5/np.sqrt(x.shape[1]),
           phase=rng.uniform(0,2*np.pi,96))
    h=embed(x,p)
    means=np.empty((7,len(domains),h.shape[1]))
    cov=np.zeros((h.shape[1],h.shape[1]))
    for c in range(7):
        for j,k in enumerate(domains):
            rows=h[(y==c)&(d==k)]
            means[c,j]=rows.mean(0)
            rows-=means[c,j]
            cov+=rows.T@rows/len(rows)
    mu=means.mean(1)
    drift=(means-mu[:,None,:]).reshape(-1,h.shape[1])
    cov=(cov+8*drift.T@drift)/len(drift)+.10*np.eye(len(cov))
    coef=np.linalg.solve(cov,(mu-mu.mean(0)).T)
    bias=-.5*((mu+mu.mean(0))*coef.T).sum(1)
    temp=max(.05,np.mean(np.diag((mu-mu.mean(0))@coef))*.3)
    p.update(coef=coef/temp,bias=bias/temp)
    return p


def scores(x,p):
    return embed(x,p)@p["coef"]+p["bias"]


def responses(bank):
    from scipy.special import softmax, expit
    # Against clean, keep the strongest of six type-specific margins.
    evidence=bank[:,:,1:]-bank[:,:,:1]
    return expit(evidence.max(2)),softmax(evidence,axis=2)


def combine(bank,cfg):
    alarm,types=responses(bank)
    return alarm@cfg["alarm_w"],np.einsum("nvc,v->nc",types,cfg["type_w"])


def calibrate(bank,y,d):
    from ticformer.c2_gate import simplex_ensemble
    if not np.isfinite(bank).all() or bank.shape[2]!=7:
        raise ValueError("Incomplete held-source predictions")
    loads=np.unique(d)
    cell=d*7+y
    if len(loads)!=3 or len(np.unique(cell))!=21:
        raise ValueError("Three validation sources required")
    w=1/np.bincount(cell)[cell]
    jam=y>0
    a,t=responses(bank)
    wa=simplex_ensemble(a,jam.astype(float),w*np.where(jam,1.,6.))
    wt=simplex_ensemble(t[jam].transpose(0,2,1).reshape(-1,t.shape[1]),
                        np.eye(6)[y[jam]-1].ravel(),np.repeat(w[jam],6))
    cfg=dict(alarm_w=wa.tolist(),type_w=wt.tolist())
    prob,types=combine(bank,cfg)
    cfg.update(select_cut(prob,types,y,d))
    return cfg


def select_cut(prob,types,y,d):
    jam=y>0
    loads=np.unique(d)
    cfg={}
    kind=types.argmax(1)+1
    cuts=np.unique(np.r_[0.,np.quantile(prob,np.linspace(0,1,201)),.5])
    metrics=[]
    for domain in loads:
        mask=d==domain
        def below(rows):
            return np.searchsorted(np.sort(prob[mask&rows]),cuts,side="left")
        def above(rows):
            return (mask&rows).sum()-below(rows)
        true_clean=below(~jam)
        far=1-true_clean/(mask&~jam).sum()
        fnr=below(jam)/(mask&jam).sum()
        f1=2*true_clean/((mask&~jam).sum()+below(np.ones(len(y),bool)))
        for c in range(1,7):
            f1+=2*above((kind==c)&(y==c))/((mask&(y==c)).sum()+above(kind==c))
        metrics.append(np.stack((f1/7,far,fnr)))
    mf,far,fnr=np.stack(metrics,axis=1)
    # Fixed objective: favor end-to-end F1 and penalize imbalanced detection.
    utility=mf-.15*(far+fnr)
    best=np.argmax(utility.mean(0)-.2*utility.std(0))
    cfg.update(cut=float(cuts[best]),validation_mf1=mf[:,best].tolist(),
               validation_far=far[:,best].tolist(),validation_fnr=fnr[:,best].tolist())
    return cfg
