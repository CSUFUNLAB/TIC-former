"""Packet support controls. No inference-batch statistics or domain labels."""
import numpy as np


def counts(x,mean,scale):
    if (x.ndim!=3 or x.shape[1:]!=(10,37) or not len(x) or not np.isfinite(x).all()
            or mean.shape!=(37,) or scale.shape!=(37,) or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or not (scale>0).all()):
        raise ValueError("Invalid KPI windows or scaler")
    keys = [15,18]
    v = x[:,:,keys].astype(float)*scale[keys]+mean[keys]
    n,g = np.rint(v).transpose(2,0,1)
    if (n<0).any() or (n>g).any() or not np.allclose(v,np.rint(v),atol=.001,rtol=0):
        raise ValueError("Invalid packet counts")
    return n,g


def fit_context(x,mean,scale):
    """Learn smooth source trends over observed global traffic, not load IDs."""
    _,g = counts(x,mean,scale)
    u = np.log1p(g.mean(1))
    knots,beta = trend_basis(u,x.mean(1,dtype=float))
    beta[:,[0,18]] = 0
    return knots,beta


def trend_basis(u,level):
    knots = np.unique(np.quantile(u,np.linspace(0,1,11)))
    # Piecewise linear interpolation fitted by ridge regression on tent bases.
    eye = np.eye(len(knots))
    design = np.column_stack([np.interp(u,knots,v) for v in eye])
    gram = design.T @ design
    beta = np.linalg.solve(gram+.001*len(u)*eye,design.T@(level-level.mean(0)))
    return knots,beta


def training_transport(x,count_col,time_col,seed):
    """Perturb learned traffic trends in model units without labels or load IDs."""
    import torch
    if (x.ndim!=3 or x.shape[1:]!=(10,37) or not len(x) or not torch.isfinite(x).all()
            or count_col==time_col or min(count_col,time_col)<0 or max(count_col,time_col)>=37):
        raise ValueError("Invalid training grid or column mapping")
    level = x.double().mean(1).numpy()
    knots,beta = trend_basis(level[:,count_col],level)
    beta[:,time_col] = 0.
    rng = np.random.default_rng(seed)

    def change(batch):
        src = batch[:,:,count_col].double().mean(1).numpy()
        dst = rng.choice(level[:,count_col],size=len(src))
        shift = np.column_stack([np.interp(dst,knots,b)-np.interp(src,knots,b) for b in beta.T])
        weight = rng.uniform(-1.,1.,size=(len(src),1))
        return batch+torch.as_tensor(shift*weight,dtype=batch.dtype)[:,None,:]

    return change


def remove_context(x,mean,scale,params):
    _,g = counts(x,mean,scale)
    u = np.log1p(g.mean(1))
    knots,beta = params
    # Endpoint clipping avoids extrapolation outside the observed training range.
    trend = np.column_stack([np.interp(u,knots,v) for v in beta.T])
    return (x-trend[:,None]).astype(x.dtype)


def pool_target(x,mean,scale):
    """Shrink noisy target moments toward same-window pooled packet moments."""
    n,_ = counts(x,mean,scale)
    total = n.sum(1,keepdims=True).clip(min=1)
    out = x.astype(float)
    for i,cv,proxy in ((1,24,29),(3,None,None),(7,26,31),(11,None,None),(13,27,32)):
        mu = x[:,:,i].astype(float)*scale[i]+mean[i]
        sd = np.maximum(x[:,:,i+1].astype(float)*scale[i+1]+mean[i+1],0.)
        mu = np.where(n>0,mu,0.)
        mu[np.abs(mu)<1e-7] = 0.
        anchor = (n*mu).sum(1,keepdims=True)/total
        ss = (n-1).clip(min=0)*sd**2
        variance = (ss+n*(mu-anchor)**2).sum(1,keepdims=True)/total
        # Two pseudo-observations: combine within- and between-bin dispersion.
        w = n/(n+2)
        m = w*mu+(1-w)*anchor
        s = np.sqrt((ss+2*variance)/(n+2)+w*(1-w)*(mu-anchor)**2)
        out[:,:,i],out[:,:,i+1] = m,s
        if cv is not None:
            out[:,:,cv] = s/(np.abs(m)+1e-6)
            out[:,:,proxy] = 2*s
    out[:,:,34:36] = out[:,:,[13,11]]/(np.abs(out[:,:,7:8])+1e-6)
    # Changed columns are in physical units. All columns are refitted downstream.
    return out.astype(x.dtype)
