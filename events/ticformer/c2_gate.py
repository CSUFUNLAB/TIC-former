"""Source-only, cost-sensitive two-stage classification. No target-batch adaptation."""
import numpy as np
from scipy.optimize import minimize


def views(x):
    # All indices follow the schema in ticformer.c2_packet.window_views.
    target = x["target"]
    frame = x["frame_mix"][:, 19:].reshape(len(target), 6, 10)
    # Relative frame RSSI, shape and retries are separated from traffic-volume summaries.
    radio = frame[:, :, :4].reshape(len(target), -1)
    counts = frame[:, :, 4:7].reshape(len(target), -1)
    retry = frame[:, :, 7:].reshape(len(target), -1)
    quality = x["quality"][:, 19:]
    control = x["link"][:, :32]
    return {"target": target, "relative": x["relative"], "radio": radio,
            "medium": np.column_stack([counts, retry, control]),
            "quality": quality, "frame": x["frame_mix"],
            "joint": np.column_stack([x["combined"], quality, control])}


def domain_check(train, val, held):
    expected = set(range(4)) - {held}
    if held not in range(4) or set(train) != expected or set(val) != expected:
        raise ValueError("Expected precisely three source loads")


def fit_view(x, y, domain, seed):
    """Two separate readouts over common random features. Only jam rows enter the type fit."""
    x = np.arcsinh(x.astype(float))
    center, scale = x.mean(0), x.std(0).clip(1e-5)
    z = ((x-center)/scale).clip(-4,4)
    domains = np.unique(domain)
    cell_id = domain*7 + y
    if len(np.unique(cell_id)) != 7*len(domains):
        raise ValueError("Missing class in a source load")
    # Discount dimensions dominated by within-class shifts between source loads.
    means = np.stack([[z[(domain==d)&(y==c)].mean(0) for d in domains] for c in range(7)])
    shift = means.var(1).mean(0)
    stable = np.sqrt(.1/(.1+shift))
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal((z.shape[1],96)) / np.linalg.norm(stable)
    phase = rng.uniform(0,2*np.pi,96)
    params = dict(center=center, scale=scale, stable=stable, projection=projection, phase=phase)
    jam = y>0
    base = 1/np.bincount(cell_id)[cell_id]
    for name, design in zip(("linear","kernel"), designs(x,params)):
        # P(clean) and P(any jam) get equal total weight, each load also contributes equally.
        weights = base*np.where(jam,1.,6.)
        params[name+"_alarm"] = solve(design, jam.astype(float), weights)
        params[name+"_kind"] = solve(design[jam], np.eye(6)[y[jam]-1], base[jam])
    return params


def designs(x, p):
    z = ((x-p["center"])/p["scale"]).clip(-4,4) * p["stable"]
    linear = np.column_stack([np.ones(len(z)), z])
    nonlinear = np.cos(z @ p["projection"] + p["phase"])
    return linear, np.column_stack([linear, nonlinear])


def solve(x,y,weight):
    g = x.T * (weight/weight.sum())
    penalty = np.eye(x.shape[1])*.025
    penalty[0,0] = 0
    return np.linalg.solve(g@x+penalty,g@y)


def scores(x,p):
    parts = designs(np.arcsinh(x.astype(float)), p)
    return np.stack([np.column_stack([u@p[k+"_alarm"], u@p[k+"_kind"]])
                     for k,u in zip(("linear","kernel"),parts)],axis=1)


def simplex_ensemble(x, y, weight):
    """Nonnegative, regularized stacking; only inner held-source predictions enter."""
    weight = weight/weight.sum()
    g = x.T*weight
    a = g@x + .02*np.eye(x.shape[1])
    b = g@y
    w = np.full(len(b),1/len(b))
    result = minimize(lambda v: .5*v@a@v-b@v, w, jac=lambda v:a@v-b,
                      method="SLSQP", bounds=[(0.,1.)]*len(w), options={"ftol":1e-10},
                      constraints=[{"type":"eq","fun":lambda v:v.sum()-1}])
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def combine(output, params):
    alarm = output[:,:,0] @ np.asarray(params["alarm_mix"])
    type_score = np.einsum("nvc,v->nc",output[:,:,1:],np.asarray(params["type_mix"]))
    return alarm, type_score


def confidence(type_scores):
    top = np.partition(type_scores, -2, axis=1)
    return top[:, -1]-top[:, -2]


def combined_cut(prob, kind, y, domain):
    """Optimize source specificity with a per-source upper limit on missed alarms."""
    margin = confidence(kind)
    domains = np.unique(domain)
    best = {}
    for alpha in (0., .125, .25, .5, 1.):
        adjusted = prob + alpha*margin
        # Largest cutoff satisfying the miss constraint in every inner domain.
        cut = min(float(np.quantile(adjusted[(domain==d)&(y!=0)], .15, method="lower"))
                  for d in domains)
        far = [(adjusted[(domain==d)&(y==0)]>=cut).mean() for d in domains]
        fnr = [(adjusted[(domain==d)&(y!=0)]<cut).mean() for d in domains]
        cost = np.mean(far)+.2*np.max(far)
        spec = dict(alpha=alpha, cut=cut, source_far=far, source_fnr=fnr, cost=float(cost))
        if alpha==0:
            best["middle"] = spec
        if "confidence" not in best or cost<best["confidence"]["cost"]:
            best["confidence"] = spec
    return best


def select(oof, y, domain):
    jam = y>0
    idx = domain*7+y
    weight = 1/np.bincount(idx)[idx]
    w = simplex_ensemble(oof[:,:,0],jam.astype(float),weight*np.where(jam,1.,6.))
    xt = oof[jam,:,1:].transpose(0,2,1).reshape(-1,len(w))
    wt = simplex_ensemble(xt,np.eye(6)[y[jam]-1].ravel(),np.repeat(weight[jam],6))
    params = {"alarm_mix":w.tolist(),"type_mix":wt.tolist()}
    prob, kind = combine(oof,params)
    params.update(combined_cut(prob,kind,y,domain))
    cuts = np.unique(np.r_[np.quantile(prob,np.linspace(0,1,401)), .5])
    far, fnr = [], []
    for d in np.unique(domain):
        negative, positive = np.sort(prob[(domain==d)&~jam]), np.sort(prob[(domain==d)&jam])
        far.append(1-np.searchsorted(negative,cuts)/len(negative))
        fnr.append(np.searchsorted(positive,cuts)/len(positive))
    far, fnr = np.array(far), np.array(fnr)
    # Balanced cost and an explicit source-domain sensitivity constraint.
    risk = (far+fnr)/2
    balanced = int(np.argmin(risk.mean(0)+.2*risk.std(0)))
    sensitive = int(np.flatnonzero(fnr.max(0)<=.10)[-1])
    for tag,k in (("balanced",balanced),("sensitive",sensitive)):
        params[tag] = dict(cut=float(cuts[k]), source_far=far[:,k].tolist(),
                           source_fnr=fnr[:,k].tolist())
    return params
