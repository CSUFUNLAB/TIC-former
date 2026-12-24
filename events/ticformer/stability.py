"""Source-only reliability of levels vs within-window fluctuations."""
import torch


def fit_load_filter(x,y,d,groups):
    """Ridge-shrink the load component of each protocol block's mean vector."""
    if (x.ndim!=3 or y.shape!=d.shape or y.shape!=(len(x),) or not torch.isfinite(x).all()
            or not groups or min(groups)<1 or sum(groups)!=x.shape[2]
            or d.unique().numel()<2 or set(y.tolist())!=set(range(7))):
        raise ValueError("Expected complete finite source training windows")
    level = x.double().mean(1)
    domains = d.unique()
    means = []
    for c in range(7):
        cells = [level[(y==c)&(d==domain)] for domain in domains]
        if any(len(cell)==0 for cell in cells):
            raise ValueError("Missing source cell")
        means.append(torch.stack([cell.mean(0) for cell in cells]))
    means = torch.stack(means)
    center = means.mean((0,1))
    drift = (means-means.mean(1,keepdim=True)).flatten(0,1)
    blocks = []
    for delta,values in zip(drift.split(groups,1),level.split(groups,1)):
        covariance = delta.T @ delta / len(delta)
        # One regularizer per layer, measured only in source level units.
        ridge = values.var(0,unbiased=False).mean().clamp_min(1e-8)
        eye = torch.eye(delta.shape[1],dtype=delta.dtype,device=x.device)
        blocks.append(torch.linalg.solve(covariance+ridge*eye,covariance))
    return center.to(x.dtype),torch.block_diag(*blocks).to(x.dtype)


def filter_levels(x,params):
    center,remove = params
    return x - ((x.mean(1)-center) @ remove)[:,None]


def fit_source(x,y,d):
    if len(d.unique())<2:
        raise ValueError("Stability estimation requires several training loads")
    levels=x.mean(1)
    cells=[]
    for c in y.unique():
        means=[]
        for domain in d.unique():
            rows=levels[(y==c)&(d==domain)]
            if len(rows)==0:
                raise ValueError("Missing class/load cell")
            means.append(rows.mean(0))
        cells.append(torch.stack(means))
    cells=torch.stack(cells)
    between=cells.mean(1).var(0,unbiased=False)
    drift=cells.var(1,unbiased=False).mean(0)
    reliability=(between/(between+drift+1e-6)).sqrt().clamp(min=.15)
    spread=(x-levels[:,None]).square().mean((0,1)).sqrt().clamp(min=.1)
    return dict(center=cells.mean((0,1)),weight=reliability,spread=spread)


def transform(x,params):
    # A single window is sufficient. No target-batch moments or load labels.
    level=x.mean(1,keepdim=True)
    dynamic=torch.asinh((x-level)/params["spread"])
    return dynamic+(level-params["center"])*params["weight"]
