"""C2 V12. Fit all source-load models before evaluating the held-out streams."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from c2_align import plans,features,KPI,EXTRA,LOADS,domain_check
from c2_packet import load,write
from ticformer.c2_align import fit as fit_view
from ticformer.c2_history import STEPS,apply,calibrate,raw_scores,smooth,block_order
from ticformer.metrics import f1_score


def read(a,domains,part):
    lengths=[]
    x,y,d=load(a.cache,domains,part,KPI if a.kpi_only else KPI+EXTRA,lengths)
    return features(x,a.kpi_only),y,d,lengths


def groups(kpi_only):
    return {mode:steps["relative"] for mode,steps in plans(kpi_only).items()}


def fit(a):
    a.runs.mkdir(parents=True,exist_ok=False)
    plan=groups(a.kpi_only)
    # Match the V11 relative ablation down to the per-view seed.
    order=list(dict.fromkeys(k for steps in plans(a.kpi_only).values() for seq in steps.values() for k in seq))
    keys=list(dict.fromkeys(k for seq in plan.values() for k in seq))
    for fold in LOADS:
        sources=[d for d in LOADS if d!=fold]
        X,y,d,_=read(a,sources,"train")
        V,vy,vd,lengths=read(a,sources,"val")
        domain_check(d,vd,LOADS.index(fold))
        for seed in a.seeds:
            dest=a.runs/str(seed)/fold
            dest.mkdir(parents=True)
            ids=np.arange(seed%3,len(y),3)
            oof={}
            for k in keys:
                state=seed+order.index(k)
                out=np.full((len(vy),14),np.nan)
                for inner in np.unique(d):
                    tr=ids[d[ids]!=inner]
                    va=vd==inner
                    p=fit_view(X[k][tr],y[tr],d[tr],state,False,prototypes=True)
                    out[va]=raw_scores(V[k][va],p)
                oof[k]=out
                final=fit_view(X[k][ids],y[ids],d[ids],state,False,prototypes=True)
                np.savez_compressed(dest/(k+".npz"),**final)
            models={}
            for mode,seq in plan.items():
                bank=np.stack([oof[k] for k in seq],axis=1)
                history=smooth(bank,lengths)
                specs={t:calibrate(history if t in ("history","full") else bank,vy,vd,t) for t in STEPS}
                models[mode]=dict(keys=seq,specs=specs)
            write(dest/"history.json",dict(seed=seed,held=fold,sources=sources,models=models))
            print(fold,seed,"fit",flush=True)


def settings(model,mode):
    c=json.loads((model/"history.json").read_text())
    if c["held"] not in LOADS or c["sources"]!=[d for d in LOADS if d!=c["held"]]:
        raise ValueError("Unexpected domains")
    spec=c["models"][mode]
    if spec["keys"]!=groups(False)[mode]:
        raise ValueError("Unexpected feature schema")
    return spec


def predict(x,model,mode,lengths,tags=STEPS,cache=None,stress_seed=None):
    specs=settings(model,mode)
    if cache is None:
        cache={}
    for k in specs["keys"]:
        if k not in cache:
            with np.load(model/(k+".npz"),allow_pickle=False) as z:
                cache[k]=raw_scores(x[k],dict(z))
    bank=np.stack([cache[k] for k in specs["keys"]],axis=1)
    history=smooth(bank,lengths) if set(tags)&{"history","full"} else None
    for t in tags:
        yield t,*apply(history if t in ("history","full") else bank,specs["specs"][t],t)
    if stress_seed is not None:
        order=block_order(len(bank),stress_seed)
        stress=smooth(bank[order],[len(bank)])[np.argsort(order)]
        yield "stress",*apply(stress,specs["specs"]["full"],"full")
        yield "stress_history",*apply(stress,specs["specs"]["history"],"history")


def evaluate(a):
    for fold in LOADS:
        for seed in a.seeds:
            c=json.loads((a.runs/str(seed)/fold/"history.json").read_text())
            if c["seed"]!=seed or c["held"]!=fold:
                raise ValueError("Mismatched model")
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for fold in LOADS:
        x,y,d,lengths=read(a,[fold],"test")
        jam=y>0
        if set(d)!={LOADS.index(fold)}:
            raise ValueError("Wrong held domain")
        for seed in a.seeds:
            sub=Path(str(seed))/fold
            dest=a.output/sub
            dest.mkdir(parents=True)
            out={"y":y}
            cache={}
            for mode in groups(a.kpi_only):
                for tag,gap,votes in predict(x,a.runs/sub,mode,lengths,cache=cache,stress_seed=seed):
                    kind=votes.argmax(1)+1
                    pred=np.where(gap>=0,kind,0)
                    code=mode+"_"+tag
                    out[code]=pred
                    out[code+"_gap"]=gap
                    out[code+"_votes"]=votes
                    rows.append(dict(seed=seed,fold=fold,mode=mode,variant=tag,
                        e2e=f1_score(y,pred,average="macro"),type_f1=f1_score(y[jam],kind[jam],average="macro"),
                        far=(pred[~jam]>0).mean(),fnr=(pred[jam]==0).mean()))
            np.savez_compressed(dest/"predictions.npz",**out)
            print(fold,seed,"eval",flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(a.output/"scores.csv",index=False)
    idx=["mode","variant"]
    main=df.groupby(idx)[["e2e","type_f1","far","fnr"]].mean()
    main["seed_std"]=df.groupby(idx+["seed"]).e2e.mean().groupby(level=[0,1]).std()
    main=main.join(df.pivot_table(index=idx,columns="fold",values="e2e")[list(LOADS)])
    main.to_csv(a.output/"summary.csv")
    print(main.round(5).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["fit","evaluate"])
    p.add_argument("--cache",type=Path,default=Path("local_data/c2_v11"))
    p.add_argument("--runs",type=Path,default=Path("history_models"))
    p.add_argument("--output",type=Path,default=Path("local_runs/c2_v12_checked"))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--kpi-only",action="store_true")
    args=p.parse_args()
    (fit if args.action=="fit" else evaluate)(args)
