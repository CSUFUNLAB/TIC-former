"""V15: compare new statistics against fixed V12 history heads."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

from c2_packet import load,prepare,write
from c2_history import (groups,read,LOADS,fit_view,domain_check,raw_scores,
                        calibrate,smooth,apply,block_order)
from c2_joint_data import sequences
from ticformer.c2_moments import KPI,POWER,CLOCK,local


def plans(kpi_only):
    plan={}
    for mode,base in groups(kpi_only).items():
        extra=list(KPI)
        p={"baseline":base,"moments":base+["moment"],"events":base+["events"]}
        if mode=="extended":
            p.update(power=base+list(POWER),clock=base+list(CLOCK))
            extra+=list(POWER+CLOCK)
        p.update(all=base+extra,base_2s=base,all_2s=base+extra)
        plan[mode]=p
    return plan


def read_new(a,domains,part):
    lengths=[]
    keys=KPI if a.kpi_only else KPI+POWER+CLOCK
    x,y,d=load(a.extra,domains,part,keys,lengths)
    return x,y,d,lengths


def fit(a):
    a.runs.mkdir(parents=True,exist_ok=False)
    plan=plans(a.kpi_only)
    for held in LOADS:
        sources=[k for k in LOADS if k!=held]
        x,y,d,_=read_new(a,sources,"train")
        v,vy,vd,n=read_new(a,sources,"val")
        domain_check(d,vd,LOADS.index(held))
        for seed in a.seeds:
            sub=Path(str(seed))/held
            old=a.base/sub
            dest=a.runs/sub
            dest.mkdir(parents=True)
            meta=json.loads((old/"views.json").read_text())
            if meta["sources"]!=sources or meta["held"]!=held or meta["seed"]!=seed:
                raise ValueError("Wrong projection split")
            with np.load(a.scores/sub/"val.npz",allow_pickle=False) as z:
                for k,target in [("y",vy),("d",vd),("lengths",n)]:
                    np.testing.assert_array_equal(z[k],target)
                bank=dict(zip(meta["keys"],z["bank"].transpose(1,0,2)))
            for k in set(k for seq in groups(a.kpi_only).values() for k in seq):
                shutil.copyfile(old/(k+".npz"),dest/(k+".npz"))
            ids=np.arange(seed%3,len(y),3)
            for i,k in enumerate(x):
                state=seed+100+i
                out=np.full((len(vy),7),np.nan,dtype=np.float32)
                for domain in np.unique(d):
                    tr=ids[d[ids]!=domain]
                    va=vd==domain
                    p=fit_view(x[k][tr],y[tr],d[tr],state,False,prototypes=True)
                    out[va]=raw_scores(v[k][va],p)[:,:7]
                bank[k]=out
                np.savez_compressed(dest/(k+".npz"),**fit_view(x[k][ids],y[ids],d[ids],state,False,prototypes=True))
            pooled={k:smooth(s,n) for k,s in bank.items()}
            settings={}
            for mode,steps in plan.items():
                settings[mode]={}
                for tag,keys in steps.items():
                    data=bank if tag.endswith("_2s") else pooled
                    cfg=calibrate(np.stack([data[k] for k in keys],1),vy,vd,"history")
                    settings[mode][tag]=dict(keys=keys,**cfg)
            write(dest/"moments.json",dict(seed=seed,held=held,sources=sources,models=settings))
            print(held,seed,"fit",flush=True)


def variants(mode):
    pairs={"type_only":("baseline","all"),"type_only_2s":("base_2s","all_2s")}
    if mode=="extended":
        pairs["power_type_only"]=("baseline","power")
    return pairs


def predict(x,root,mode,lengths,tags=None,stress_seed=None,cache=None):
    pairs=variants(mode)
    wanted=list(tags) if tags is not None else list(plans(False)[mode])+list(pairs)
    needed=list(dict.fromkeys(k for t in wanted for k in pairs.get(t,(t,))))
    results=dict((t,(gap,votes)) for t,gap,votes in
                 _raw(x,root,mode,lengths,needed,stress_seed,cache))
    for tag in wanted:
        alarm,kind=pairs.get(tag,(tag,tag))
        yield tag,results[alarm][0],results[kind][1]
        if stress_seed is not None and "stress_"+alarm in results and "stress_"+kind in results:
            yield "stress_"+tag,results["stress_"+alarm][0],results["stress_"+kind][1]


def _raw(x,root,mode,lengths,tags=None,stress_seed=None,cache=None):
    cfg=json.loads((root/"moments.json").read_text())
    if cfg["held"] not in LOADS or cfg["sources"]!=[k for k in LOADS if k!=cfg["held"]]:
        raise ValueError("Unexpected source domains")
    params=cfg["models"][mode]
    if cache is None:
        cache={}
    for tag in tags or params:
        spec=params[tag]
        keys=spec["keys"]
        if keys!=plans(False)[mode][tag]:
            raise ValueError("Invalid input schema")
        for k in keys:
            if k not in cache:
                raw=sequences(x,[k],root)[:,0]
                cache[k]=(raw,smooth(raw,lengths))
        col=0 if tag.endswith("_2s") else 1
        bank=np.stack([cache[k][col] for k in keys],1)
        yield tag,*apply(bank,spec,"history")
        if stress_seed is not None and tag in ("baseline","all","power"):
            order=block_order(len(bank),stress_seed)
            perm=np.stack([cache[k][0][order] for k in keys],1)
            stress=smooth(perm,[len(bank)])[np.argsort(order)]
            yield "stress_"+tag,*apply(stress,spec,"history")


def evaluate(a):
    for fold in LOADS:
        for seed in a.seeds:
            cfg=json.loads((a.runs/str(seed)/fold/"moments.json").read_text())
            if cfg["seed"]!=seed or cfg["held"]!=fold:
                raise ValueError("Mismatched fold")
    a.output.mkdir(parents=True,exist_ok=False)
    for fold in LOADS:
        old,y,d,n=read(a,[fold],"test")
        x,ny,nd,nn=read_new(a,[fold],"test")
        for left,right in [(ny,y),(nd,d),(nn,n)]:
            np.testing.assert_array_equal(left,right)
        x.update(old)
        for seed in a.seeds:
            sub=Path(str(seed))/fold
            dest=a.output/sub
            dest.mkdir(parents=True)
            pred={"y":y}
            cache={}
            for mode in groups(a.kpi_only):
                for tag,gap,votes in predict(x,a.runs/sub,mode,n,stress_seed=seed,cache=cache):
                    key=mode+"_"+tag
                    pred[key+"_gap"]=gap
                    pred[key+"_votes"]=votes
                    pred[key]=np.where(gap>=0,votes.argmax(1)+1,0)
            np.savez_compressed(dest/"predictions.npz",**pred)
            print(fold,seed,"eval",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","fit","evaluate"])
    p.add_argument("--data",type=Path)
    p.add_argument("--capture",type=Path)
    p.add_argument("--cache",type=Path,default=Path("local_data/c2_v11"))
    p.add_argument("--extra",type=Path,default=Path("local_data/c2_v15"))
    p.add_argument("--base",type=Path,default=Path("projections"))
    p.add_argument("--scores",type=Path,default=Path("local_data/joint"))
    p.add_argument("--runs",type=Path,default=Path("moment_models"))
    p.add_argument("--output",type=Path,default=Path("local_runs/c2_v15_checked"))
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--kpi-only",action="store_true")
    a=p.parse_args()
    if a.action=="prepare":
        if a.data is None or (a.capture is None and not a.kpi_only):
            p.error("Supply --data and either --capture or --kpi-only")
        a.cache=a.extra
        prepare(a,local)
    else:
        (fit if a.action=="fit" else evaluate)(a)
