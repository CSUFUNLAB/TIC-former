"""C2 V11: staged ablations of RSSI normalization, relative features and source alignment."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from c2_packet import load, write, LOADS, prepare
from ticformer import c2_align as align, c2_contrast as cc
from ticformer.c2_gate import views,domain_check
from ticformer.metrics import f1_score

STEPS=("base","normalized","relative","aligned","source_choice")
KPI=("target","relative","level","power","service","coupling")
EXTRA=("link","quality","combined","frame_mix","timing","mcs","rate","rssi","change","offsets","shares","shape")


def plans(kpi_only):
    base=["target","relative"]
    norm=base+["power"]
    rel=norm+["service","coupling"]
    groups={"kpi":[base+["level"],norm,rel]}
    if not kpi_only:
        f=base+["radio","frame","quality","medium","timing","mcs","rate","change"]
        n=f+["power","offsets"]
        groups["extended"]=[f+["rssi","joint"],n,n+["service","coupling","shares","shape"]]
    plan={}
    for mode,seq in groups.items():
        aligned=["align_"+k for k in seq[-1]]
        plan[mode]=dict(zip(STEPS[:4],seq+[aligned]))
    return plan


def features(x,kpi_only):
    if not kpi_only:
        x.update(views(x))
    return x


def read(a,domains,part):
    x,y,d=load(a.cache,domains,part,KPI if a.kpi_only else KPI+EXTRA)
    return features(x,a.kpi_only),y,d


def key_name(key):
    return key.removeprefix("align_")


def fit(a):
    a.runs.mkdir(parents=True,exist_ok=False)
    plan=plans(a.kpi_only)
    keys=list(dict.fromkeys(k for steps in plan.values() for group in steps.values() for k in group))
    for fold in LOADS:
        sources=[k for k in LOADS if k!=fold]
        X,y,d=read(a,sources,"train")
        V,vy,vd=read(a,sources,"val")
        domain_check(d,vd,LOADS.index(fold))
        for seed in a.seeds:
            dest=a.runs/str(seed)/fold
            dest.mkdir(parents=True)
            ids=np.arange(seed%3,len(y),3)
            bank={}
            for key in keys:
                k=key_name(key)
                state=seed+keys.index(k)
                oof=np.full((len(vy),7),np.nan)
                for inner in np.unique(d):
                    tr=ids[d[ids]!=inner]
                    va=vd==inner
                    params=align.fit(X[k][tr],y[tr],d[tr],state,key!=k)
                    oof[va]=align.score(V[k][va],params)
                bank[key]=oof
                np.savez(dest/(key+".npz"),**align.fit(X[k][ids],y[ids],d[ids],state,key!=k))
            models={}
            for mode,steps in plan.items():
                specs={}
                for tag,group in steps.items():
                    cfg=cc.calibrate(np.stack([bank[k] for k in group],axis=1),vy,vd)
                    v=np.array(cfg["validation_mf1"])
                    specs[tag]=dict(keys=group,utility=float(v.mean()-.2*v.std()),**cfg)
                choice=max(specs,key=lambda t:specs[t]["utility"])
                models[mode]=dict(choice=choice,specs=specs)
            write(dest/"model.json",dict(seed=seed,held=fold,sources=sources,models=models))
            print(fold,seed,{k:v["choice"] for k,v in models.items()},flush=True)


def predict(x,model,mode,tags=STEPS,bank=None):
    cfg=json.loads((model/"model.json").read_text())["models"][mode]
    if bank is None:
        bank={}
    result={}
    for tag in tags:
        step=cfg["choice"] if tag=="source_choice" else tag
        spec=cfg["specs"][step]
        for key in spec["keys"]:
            if key not in bank:
                with np.load(model/(key+".npz"),allow_pickle=False) as z:
                    bank[key]=align.score(x[key_name(key)],dict(z))
        margin,votes=cc.combine(np.stack([bank[k] for k in spec["keys"]],axis=1),spec)
        result[tag]=(margin-spec["cut"],votes,step)
    return result


def evaluate(a):
    for fold in LOADS:
        for seed in a.seeds:
            cfg=json.loads((a.runs/str(seed)/fold/"model.json").read_text())
            if (cfg["seed"]!=seed or cfg["held"]!=fold or set(cfg["sources"])!=set(LOADS)-{fold}):
                raise ValueError("Wrong checkpoint")
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for fold in LOADS:
        x,y,d=read(a,[fold],"test")
        if set(d)!={LOADS.index(fold)}:
            raise ValueError("Wrong test load")
        jam=y>0
        for seed in a.seeds:
            sub=Path(str(seed))/fold
            dest=a.output/sub
            dest.mkdir(parents=True)
            out={"y":y}
            bank={}
            for mode in plans(a.kpi_only):
                for tag,(gap,votes,step) in predict(x,a.runs/sub,mode,bank=bank).items():
                    kind=votes.argmax(1)+1
                    pred=np.where(gap>=0,kind,0)
                    code=mode+"_"+tag
                    out[code]=pred
                    if tag!="source_choice":
                        out[code+"_gap"]=gap
                        out[code+"_votes"]=votes
                    rows.append(dict(seed=seed,fold=fold,mode=mode,variant=tag,selected=step,
                        e2e=f1_score(y,pred,average="macro"),type_f1=f1_score(y[jam],kind[jam],average="macro"),
                        far=(pred[~jam]!=0).mean(),fnr=(pred[jam]==0).mean()))
            np.savez_compressed(dest/"predictions.npz",**out)
            print(seed,fold,flush=True)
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
    p.add_argument("action",choices=["prepare","fit","evaluate"])
    p.add_argument("--data",type=Path)
    p.add_argument("--capture",type=Path)
    p.add_argument("--cache",type=Path,default=Path("local_data/c2_v11"))
    p.add_argument("--runs",type=Path,default=Path("align_models"))
    p.add_argument("--output",type=Path,default=Path("local_runs/c2_v11_eval"))
    p.add_argument("--kpi-only",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    a=p.parse_args()
    if a.action=="prepare":
        if a.data is None or (a.capture is None and not a.kpi_only):
            p.error("Provide --data and either --capture or --kpi-only")
        prepare(a,align.extract)
    else:
        (fit if a.action=="fit" else evaluate)(a)
