"""Build V14 source-held score features; export unseen scores only after neural fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
from c2_history import read,groups,plans,LOADS,domain_check,fit_view,write,raw_scores,smooth,calibrate


def sequences(x,keys,model):
    out=[]
    for k in keys:
        with np.load(model/(k+".npz"),allow_pickle=False) as p:
            out.append(raw_scores(x[k],dict(p))[:,:7])
    return np.stack(out,axis=1).astype(np.float32)


def save(dest,bank,y,d,lengths):
    if not np.isfinite(bank).all() or sum(lengths)!=len(y):
        raise ValueError("Incomplete scores or boundaries")
    np.savez(dest,bank=bank.astype(np.float32),y=y,d=d,lengths=np.asarray(lengths))


def fit(a):
    a.runs.mkdir(parents=True,exist_ok=False)
    a.scores.mkdir(parents=True,exist_ok=False)
    plan=groups(a.kpi_only)
    keys=list(dict.fromkeys(k for seq in plan.values() for k in seq))
    order=list(dict.fromkeys(k for steps in plans(a.kpi_only).values() for seq in steps.values() for k in seq))
    for held in LOADS:
        sources=[f for f in LOADS if f!=held]
        x,y,d,n=read(a,sources,"train")
        v,vy,vd,vn=read(a,sources,"val")
        domain_check(d,vd,LOADS.index(held))
        for seed in a.seeds:
            sub=Path(str(seed))/held
            dest=a.runs/sub
            dest.mkdir(parents=True)
            (a.scores/sub).mkdir(parents=True)
            ids=np.arange(seed%3,len(y),3)
            train=np.full((len(y),len(keys),7),np.nan,dtype=np.float32)
            val=np.full((len(vy),len(keys),7),np.nan,dtype=np.float32)
            for j,k in enumerate(keys):
                state=seed+order.index(k)
                for inner in np.unique(d):
                    tr=ids[d[ids]!=inner]
                    if set(d[tr])!=set(d)-{inner}:
                        raise ValueError("Inner split mismatch")
                    p=fit_view(x[k][tr],y[tr],d[tr],state,False,prototypes=True)
                    train[d==inner,j]=raw_scores(x[k][d==inner],p)[:,:7]
                    val[vd==inner,j]=raw_scores(v[k][vd==inner],p)[:,:7]
                p=fit_view(x[k][ids],y[ids],d[ids],state,False,prototypes=True)
                np.savez_compressed(dest/(k+".npz"),**p)
            meta=dict(seed=seed,held=held,sources=sources,keys=keys,
                      modes={m:[keys.index(k) for k in seq] for m,seq in plan.items()})
            write(dest/"views.json",meta)
            save(a.scores/sub/"train.npz",train,y,d,n)
            save(a.scores/sub/"val.npz",val,vy,vd,vn)
            print(held,seed,"source scores",flush=True)


def controls(a):
    # Reconstruct the V12 detector from source validation only, without old predictions.
    for held in LOADS:
        for seed in a.seeds:
            sub=Path(str(seed))/held
            dest=a.runs/sub
            cfg=json.loads((dest/"views.json").read_text())
            with np.load(a.scores/sub/"val.npz",allow_pickle=False) as z:
                bank,y,d,n=z["bank"],z["y"],z["d"],z["lengths"]
            if set(d)!=set(range(4))-{LOADS.index(held)}:
                raise ValueError("Wrong source set")
            frozen={mode:calibrate(smooth(bank[:,idx],n),y,d,"history")
                    for mode,idx in cfg["modes"].items()}
            write(dest/"controls.json",frozen)


def test(a):
    for held in LOADS:
        for seed in a.seeds:
            dest=a.runs/str(seed)/held
            for mode in groups(a.kpi_only):
                if not (dest/(mode+".json")).is_file():
                    raise ValueError("Fit all neural heads before exporting test scores")
    for held in LOADS:
        x,y,d,n=read(a,[held],"test")
        for seed in a.seeds:
            sub=Path(str(seed))/held
            dest=a.runs/sub
            cfg=json.loads((dest/"views.json").read_text())
            if cfg["held"]!=held or cfg["seed"]!=seed or set(d)!={LOADS.index(held)}:
                raise ValueError("Wrong held load")
            bank=sequences(x,cfg["keys"],dest)
            file=a.scores/sub/"test.npz"
            file.parent.mkdir(parents=True,exist_ok=True)
            if file.exists():
                raise FileExistsError(file)
            save(file,bank,y,d,n)
            print(held,seed,"test scores",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["fit","controls","test"])
    p.add_argument("--runs",type=Path,default=Path("joint_models"))
    p.add_argument("--scores",type=Path,default=Path("local_data/joint"))
    p.add_argument("--cache",type=Path,default=Path("local_data/c2_v11"))
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--kpi-only",action="store_true")
    a=p.parse_args()
    {"fit":fit,"controls":controls,"test":test}[a.action](a)
