"""Fit source-only V17 count heads, then replay against cached or recomputed V16 scores."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from c2_profile import (BANK, POWER_KEYS, OOF_KEYS, LOADS, main_data, score_bank,
                        domain_check, fit_view, block_order, write, v15)
from c2_consensus import pool, change_lengths, GATE
from c2_packet import load
from prepare import LABELS, EXPECTED
from ticformer.c2_packet import segments
from ticformer.c2_events import GROUPS, counts, gates, types
from ticformer.c2_align import score
from ticformer.c2_contrast import select_cut

WIDTHS = {"local":1,"history":0,"long":151,"adapt":151}
KEYS = tuple(GROUPS)


def prepare(a):
    a.events.mkdir(parents=True,exist_ok=False)
    for i,fold in enumerate(LOADS):
        for j,name in enumerate(LABELS):
            path, = (a.data/"capture9").glob(f"{name}_*_{fold}_round1.npz")
            x = counts([a.data/f"capture{k}"/path.name for k in (9,15,16)])
            n = EXPECTED[j][i]
            if any(len(z)!=n for z in x.values()):
                raise ValueError("Unexpected window count")
            for part,sl in segments(n+9).items():
                np.savez(a.events/f"{fold}_{j}_{part}.npz",**{k:v[sl] for k,v in x.items()})


def train(a):
    a.runs.mkdir(parents=True,exist_ok=False)
    for fold in LOADS:
        sources = [k for k in LOADS if k!=fold]
        x,y,d = load(a.events,sources,"train",KEYS)
        n = []
        _,vy,vd = load(a.events,sources,"val",KEYS,n)
        domain_check(d,vd,LOADS.index(fold))
        # Tail distributions are a V16 view, not in the original V14 cache.
        h,hy,hd = load(a.profile,sources,"train",["tails"])
        w,wy,wd = load(a.profile,sources,"val",["tails"])
        for u,v in [(hy,y),(hd,d),(wy,vy),(wd,vd)]:
            np.testing.assert_array_equal(u,v)
        from c2_profile import KEYS as PROFILE, POWER
        for seed in a.seeds:
            sub = Path(str(seed))/fold
            dest = a.runs/sub
            dest.mkdir(parents=True)
            ids = np.arange(seed%3,len(y),3)
            for i,k in enumerate(KEYS):
                state = fit_view(x[k][ids],y[ids],d[ids],seed+300+i,False)
                np.savez_compressed(dest/(k+".npz"),**state)
            with np.load(a.scores/sub/"val.npz") as z:
                for k,t in [("y",vy),("d",vd),("lengths",n)]:
                    np.testing.assert_array_equal(z[k],t)
                bank = dict(zip(OOF_KEYS,z["bank"].transpose(1,0,2)))
            tail = np.full((len(vy),7),np.nan,np.float32)
            for domain in np.unique(d):
                tr = ids[d[ids]!=domain]
                va = vd==domain
                params = fit_view(h["tails"][tr],y[tr],d[tr],
                                  seed+200+len(POWER)+PROFILE.index("tails"),False)
                s = score(w["tails"][va],params)
                tail[va,0] = s[:,1:].max(1)-s[:,0]
                tail[va,1:] = s[:,1:]
            bank["tails"] = tail
            names = ["timing","rate","tails"]
            raw = np.stack([bank[k] for k in names],1)
            cuts = {}
            for tag,width in WIDTHS.items():
                if tag=="adapt":
                    continue
                arr = pool(raw,n,width)
                vote = softmax(arr[:,:,1:],axis=2).mean(1)
                cuts[tag] = {key:select_cut(p,vote,vy,vd) for key,p in gates(arr,names).items()}
            write(dest/"events.json",dict(seed=seed,held=fold,sources=sources,cuts=cuts))
            print("fit",sub,flush=True)


def event_scores(x,root):
    out = []
    for k in KEYS:
        with np.load(root/(k+".npz")) as p:
            out.append(score(x[k],dict(p)))
    return np.stack(out,axis=1).astype(np.float32)


def predict(raw,extra,n,spec,cfg,old,tag):
    if spec["keys"]!=POWER_KEYS or old["gate"]!=GATE:
        raise ValueError("Mismatched views")
    ns = change_lengths(raw,n) if tag=="adapt" else n
    arr = pool(raw,ns,WIDTHS[tag])
    e = pool(extra,ns,WIDTHS[tag])
    votes = softmax(arr[:,:len(POWER_KEYS),1:],axis=2)
    t = np.einsum("nvc,vc->nc",votes,np.asarray(spec["type_w"]))
    t = .75*t+.25*votes[:,BANK.index("frame")]
    stages = types(t,e)
    from scipy.special import expit
    old_prob = expit(arr[:,[BANK.index(k) for k in GATE],0]).mean(1)
    old_tags = ("long","local","history") if tag=="adapt" else (tag,)
    gaps = {"base":old_prob-np.mean([old["cuts"][k]["cut"] for k in old_tags])}
    for key,prob in gates(arr,BANK).items():
        gaps[key] = prob-np.mean([cfg["cuts"][k][key]["cut"] for k in old_tags])
    return gaps,stages


def replay(a):
    a.output.mkdir(parents=True,exist_ok=False)
    for fold in LOADS:
        n = []
        x,y,d = load(a.events,[fold],"test",KEYS,n)
        if a.bank is None:
            orig,yo,do,no = main_data(a,[fold],"test")
            for u,v in [(yo,y),(do,d),(no,n)]:
                np.testing.assert_array_equal(u,v)
        for seed in a.seeds:
            sub = Path(str(seed))/fold
            dest = a.output/sub
            dest.mkdir(parents=True)
            cfg = json.loads((a.runs/sub/"events.json").read_text())
            old = json.loads((a.consensus/sub/"consensus.json").read_text())
            for p in (cfg,old):
                if p["seed"]!=seed or p["held"]!=fold or p["sources"]!=[j for j in LOADS if j!=fold]:
                    raise ValueError("Incorrect split")
            spec = v15(a,sub)["power"]
            extra = event_scores(x,a.runs/sub)
            if a.bank is None:
                raw = score_bank(orig,a.base/sub,a.models/sub)
            else:
                raw = np.load(a.bank/sub/"raw.npy")
                np.testing.assert_array_equal(n,np.load(a.bank/sub/"lengths.npy"))
            pred = {"y":y}
            for prefix,order,ns in [("",np.arange(len(y)),n),
                                    ("stress_",block_order(len(y),seed),[len(y)])]:
                inv = np.argsort(order)
                for tag in WIDTHS:
                    gaps,votes = predict(raw[order],extra[order],ns,spec,cfg,old,tag)
                    for group,items in [("gate",gaps),("type",votes)]:
                        for k,v in items.items():
                            pred[prefix+tag+"_"+group+"_"+k] = v[inv]
            np.savez(dest/"predictions.npz",**pred)
            print("eval",sub,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","fit","evaluate"])
    for key,default in dict(data="local_data",cache="local_data/c2_v11",extra="local_data/c2_v15",
            profile="local_data/c2_v16",events="local_data/c2_v17",base="moment_models",
            scores="local_data/joint",models="profile_models",consensus="consensus_models",
            runs="event_models",output="local_runs/c2_events_checked").items():
        p.add_argument("--"+key,type=Path,default=Path(default))
    p.add_argument("--bank",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    a = p.parse_args()
    a.kpi_only = False
    {"prepare":prepare,"fit":train,"evaluate":replay}[a.action](a)
