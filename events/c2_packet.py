"""C2 packet-moment experiment. Prepare, fit and evaluate are intentionally separate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from ticformer.c2_packet import make_windows, window_views, segments
from ticformer.metrics import f1_score

LOADS = ("bg2M", "bg10M", "bg20M", "bg35M")
VIEWS = {"kpi": ("target", "relative", "level"), "pcap": ("corrected", "frame_mix", "combined")}
VIEWS["link"] = ("link", "quality", "extended")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def prepare(a,extract=window_views):
    from prepare import BASE24_FEATURES, EXPECTED, LABELS
    manifest = pd.read_csv(Path(__file__).parent / "docs/data_manifest.csv")
    checks = dict(zip(manifest.filename, manifest.sha256))
    a.cache.mkdir(parents=True, exist_ok=False)
    for d, domain in enumerate(LOADS):
        for y, label in enumerate(LABELS):
            path, = a.data.glob("exp_" + label + "_*_" + domain + "_round1_merged_kpi.csv")
            if hashlib.sha256(path.read_bytes()).hexdigest() != checks[path.name]:
                raise ValueError("Unexpected CSV contents")
            frame = pd.read_csv(path).iloc[10:]
            if len(frame)-9 != EXPECTED[y][d] or not frame.label.eq(label).all() or not frame.bg_bw.eq(domain[2:]).all():
                raise ValueError("Unexpected label, length or load")
            rows = frame[BASE24_FEATURES].to_numpy(dtype=float)
            extra = None
            if a.capture:
                with np.load(a.capture / (path.name[4:-len("_merged_kpi.csv")]+".npz"), allow_pickle=False) as z:
                    extra = dict(zip(z["columns"], make_windows(z["values"][10:].astype(float)).transpose(2, 0, 1)))
            f = extract(make_windows(rows), extra)
            for part, sl in segments(len(rows)).items():
                np.savez(a.cache / f"{domain}_{y}_{part}.npz", **{k:v[sl] for k,v in f.items()})


def load(cache, domains, part, views, lengths=None):
    X = {v: [] for v in views}
    Y, D = [], []
    for c in range(7):
        for d in domains:
            with np.load(cache / f"{d}_{c}_{part}.npz", allow_pickle=False) as z:
                for v in views:
                    X[v].append(z[v])
            n = len(X[views[0]][-1])
            if lengths is not None:
                lengths.append(n)
            Y.extend([c]*n)
            D.extend([LOADS.index(d)]*n)
    return {v:np.vstack(xs) for v,xs in X.items()}, np.array(Y), np.array(D)


def fit_expert(x, y, d, seed):
    # Compress heavy tails and weight dimensions by class stability across source loads.
    x = np.arcsinh(x).astype(float)
    center, scale = x.mean(0), x.std(0).clip(1e-4)
    z = ((x-center)/scale).clip(-4, 4)
    cells = np.stack([[z[(y==c)&(d==j)].mean(0) for j in np.unique(d)] for c in range(7)])
    drift = cells.var(1).mean(0)
    signal = cells.mean(1).var(0)
    weight = np.sqrt((.02+signal)/(.1+signal+2*drift))
    proj = np.random.default_rng(seed).normal(size=(z.shape[1],160)) / np.linalg.norm(weight)
    u = np.column_stack([np.ones(len(z)), z*weight, np.cos((z*weight)@proj)*.5])
    penalty = np.eye(u.shape[1])*len(z)*.012
    penalty[0,0] = 0
    coef = np.linalg.solve(u.T@u+penalty, u.T@np.eye(7)[y])
    # Retain only the numeric arrays of each tree; no pickle or executable model is needed.
    forest = ExtraTreesClassifier(n_estimators=32, min_samples_leaf=5, random_state=seed, n_jobs=1).fit(z, y)
    trees = [e.tree_ for e in forest.estimators_]
    offsets = np.cumsum([0]+[t.node_count for t in trees[:-1]])
    def cat(field):
        return np.concatenate([getattr(t,field) for t in trees])
    values = cat("value")[:,0,:]
    return dict(center=center, scale=scale, weight=weight, proj=proj, coef=coef,
                starts=offsets, left=np.concatenate([np.where(t.children_left<0,-1,t.children_left+o) for t,o in zip(trees,offsets)]),
                right=np.concatenate([np.where(t.children_right<0,-1,t.children_right+o) for t,o in zip(trees,offsets)]),
                feature=cat("feature"), cut=cat("threshold"), prob=values/values.sum(1,keepdims=True))


def predict(x, m):
    z = ((np.arcsinh(x).astype(float)-m["center"])/m["scale"]).clip(-4,4)
    weighted = z*m["weight"]
    u = np.column_stack([np.ones(len(z)), weighted, np.cos(weighted@m["proj"])*.5])
    scores = u@m["coef"]
    z = z.astype("float32")
    nodes = np.tile(m["starts"], (len(z),1))
    rows = np.arange(len(z))[:,None]
    for _ in range(128):
        left = m["left"][nodes]
        if np.all(left<0):
            break
        cond = z[rows, m["feature"][nodes]] <= m["cut"][nodes]
        nodes = np.where(left<0, nodes, np.where(cond,left,m["right"][nodes]))
    else:
        raise ValueError("Invalid tree depth")
    return np.stack([scores, m["prob"][nodes].mean(1)])


def select(oof, y, d):
    # Soft weighting based only on the three inner source holdouts.
    keys = list(oof)
    pred = np.concatenate([oof[k] for k in keys])
    errs = np.stack([np.square(pred[:,d==j,:] - np.eye(7)[y[d==j]]).sum(2).mean(1) for j in np.unique(d)])
    loss = errs.mean(0) + .25*errs.std(0)
    weights = np.exp(-10*(loss-loss.min()))
    weights /= weights.sum()
    scores = (pred * weights[:,None,None]).sum(0)
    kind = scores[:,1:].argmax(1)+1
    margin = scores[:,0]-scores[:,1:].max(1)
    cuts = np.linspace(-.4,.4,41)
    def objective(t):
        out = np.where(margin>=t,0,kind)
        return np.mean([f1_score(y[d==j],out[d==j],average="macro") for j in np.unique(d)])
    grid = [objective(t) for t in cuts]
    # Independent operating point with an explicit false-alarm cost.
    def cost(t):
        far = (margin[y==0] < t).mean()
        fnr = (margin[y!=0] >= t).mean()
        return .5*(far+fnr)
    balanced = float(cuts[np.argmin([cost(t) for t in cuts])])
    return dict(keys=keys, weights=weights.tolist(), inner_error=errs.tolist(),
                threshold=float(cuts[np.argmax(grid)]), balanced=balanced, inner_mf1=float(max(grid)))


def fit(a):
    a.runs.mkdir(parents=True, exist_ok=False)
    views = [k for mode in a.modes for k in VIEWS[mode]]
    for fold in LOADS:
        sources = [k for k in LOADS if k != fold]
        X,y,d = load(a.cache,sources,"train",views)
        V,vy,vd = load(a.cache,sources,"val",views)
        if LOADS.index(fold) in set(d) | set(vd):
            raise ValueError("Outer holdout included")
        for seed in a.seeds:
            out = a.runs/str(seed)/fold
            out.mkdir(parents=True)
            oof = {}
            for k in views:
                oof[k] = np.zeros((2,len(vy),7))
                # Subsample overlapping training windows, not validation or test.
                idx = np.arange(seed % 3, len(y), 3)
                for j in np.unique(d):
                    tr, va = idx[d[idx]!=j], vd==j
                    m=fit_expert(X[k][tr], y[tr], d[tr], seed)
                    oof[k][:,va,:]=predict(V[k][va],m)
                np.savez(out/(k+".npz"), **fit_expert(X[k][idx], y[idx], d[idx], seed))
            params = {mode:select({k:oof[k] for k in VIEWS[mode]},vy,vd) for mode in a.modes}
            # Only the follow-up link experiment included this secondary operating point.
            for mode in params:
                if mode != "link":
                    params[mode].pop("balanced")
            write(out/"selection.json", dict(sources=sources, held=fold, seed=seed, params=params))
            print(fold,seed,{k:round(p["inner_mf1"],4) for k,p in params.items()},flush=True)


def softmax(x):
    p = np.exp(x - x.max(1,keepdims=True))
    return p / p.sum(1,keepdims=True)


def evaluate(a):
    rows = []
    if not all((a.runs/str(seed)/fold/"selection.json").is_file() for seed in a.seeds for fold in LOADS):
        raise ValueError("Complete all source fits first")
    for fold in LOADS:
        X,y,d = load(a.cache,[fold],"test",[k for mode in a.modes for k in VIEWS[mode]])
        if not np.all(d == LOADS.index(fold)):
            raise ValueError("Test fold mismatch")
        for seed in a.seeds:
            out = a.runs/str(seed)/fold
            cfg = json.loads((out/"selection.json").read_text(encoding="utf-8"))
            if cfg["held"]!=fold or fold in cfg["sources"] or seed!=cfg["seed"]:
                raise ValueError("Training provenance mismatch")
            with np.load(a.tic/str(seed)/("fold_"+fold)/"predictions.npz",allow_pickle=False) as z:
                if not np.array_equal(y,z["y"]):
                    raise ValueError("TIC output alignment failed")
                logits = z["logits_tic"]
            tic_alarm = softmax(logits[:,:2]/4)[:,1] - .5
            tic_type = softmax(logits[:,2:]/4)
            saved = dict(y=y)
            for mode in a.modes:
                spec=cfg["params"][mode]
                parts=[]
                for k in spec["keys"]:
                    with np.load(out/(k+".npz"),allow_pickle=False) as z:
                        parts.append(predict(X[k],dict(z)))
                scores = (np.concatenate(parts)*np.asarray(spec["weights"])[:,None,None]).sum(0)
                types = scores[:,1:]
                gap = types.max(1)-scores[:,0]+spec["threshold"]
                candidates = [(mode,gap,types),
                              (mode+"_tic",.75*gap+.25*tic_alarm,.75*types+.25*tic_type)]
                if "balanced" in spec:
                    candidates.append((mode+"_balanced",gap-spec["threshold"]+spec["balanced"],types))
                for key, margin, kind in candidates:
                    category = kind.argmax(1)+1
                    alarm = margin>0
                    pred = np.where(alarm,category,0)
                    jam=y>0
                    saved[key+"_kind"]=category
                    saved[key+"_margin"]=margin
                    saved[key]=pred
                    rows.append(dict(method=key,seed=seed,fold=fold,n=len(y),
                        e2e_mf1=f1_score(y,pred,average="macro"), far=alarm[~jam].mean(),
                        fnr=1-alarm[jam].mean(), type_mf1=f1_score(y[jam],category[jam],average="macro"),
                        alarm_f1=f1_score(jam,alarm)))
            np.savez_compressed(out/"predictions.npz",**saved)
            print(fold,seed,{r["method"]:round(r["e2e_mf1"],4) for r in rows
                             if r["fold"]==fold and r["seed"]==seed},flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(a.runs/"scores.csv",index=False)
    grouped=df.groupby("method")
    summary=grouped[["e2e_mf1","far","fnr","type_mf1","alarm_f1"]].mean()
    summary["seed_std"]=df.groupby(["method","seed"]).e2e_mf1.mean().groupby(level=0).std()
    summary=summary.join(df.pivot_table(index="method",columns="fold",values="e2e_mf1")[list(LOADS)])
    summary.to_csv(a.runs/"summary.csv")
    print(summary.round(5).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare","fit","evaluate"])
    p.add_argument("--data", type=Path)
    p.add_argument("--capture", type=Path)
    p.add_argument("--cache", type=Path, default=Path("local_data/v7_packets"))
    p.add_argument("--runs", type=Path, default=Path("local_runs/c2_v7"))
    p.add_argument("--tic", type=Path, default=Path("local_runs/c2_logits7"))
    p.add_argument("--modes", nargs="+", choices=list(VIEWS), default=["kpi","pcap"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    a=p.parse_args()
    if a.action=="prepare":
        if a.data is None:
            p.error("Supply --data with the round1 directory")
        prepare(a)
    elif a.action=="fit":
        fit(a)
    else:
        evaluate(a)


if __name__=="__main__":
    main()
