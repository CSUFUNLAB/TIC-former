"""V16b: a fixed cross-view alarm, with V15 type weights. Post-hoc C2 experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit,softmax
from c2_profile import (BASE, OOF_KEYS, POWER_KEYS, KEYS, POWER, BANK, main_data, v15,
                        fit_view, raw_scores, score_bank, domain_check, block_order, smooth)
from c2_packet import load, write, LOADS
from ticformer.c2_contrast import select_cut
from ticformer.c2_stable import trailing

GATE = ["rate","timing","retry_sizes","transitions"]
DURATIONS = {"local":1,"history":0,"uniform":51,"long":151}
TYPES = ("power","mix")
VARIANTS = [name+"_"+t for name in (*DURATIONS,"adapt12","adapt32") for t in TYPES]


def pool(raw,n,width):
    if not width:
        return smooth(raw,n)
    if width==1:
        return raw
    return trailing(raw.reshape(len(raw),-1),n,width).reshape(raw.shape)


def fit(a):
    a.runs.mkdir(parents=True,exist_ok=False)
    for fold in LOADS:
        sources = [j for j in LOADS if j!=fold]
        views = GATE[2:]
        x,y,d = load(a.profile,sources,"train",views)
        n = []
        v,vy,vd = load(a.profile,sources,"val",views,n)
        domain_check(d,vd,LOADS.index(fold))
        for seed in a.seeds:
            sub = Path(str(seed))/fold
            dest = a.runs/sub
            dest.mkdir(parents=True)
            v15(a,sub)
            with np.load(a.scores/sub/"val.npz") as z:
                for k,t in [("y",vy),("d",vd),("lengths",n)]:
                    np.testing.assert_array_equal(z[k],t)
                bank = dict(zip(OOF_KEYS,z["bank"].transpose(1,0,2)))
            ids = np.arange(seed%3,len(y),3)
            for key in views:
                state = seed+200+len(POWER)+KEYS.index(key)
                out = np.full((len(vy),7),np.nan,np.float32)
                for held in np.unique(d):
                    tr = ids[d[ids]!=held]
                    va = vd==held
                    params = fit_view(x[key][tr],y[tr],d[tr],state,False,prototypes=True)
                    out[va] = raw_scores(v[key][va],params)[:,:7]
                bank[key] = out
            raw = np.stack([bank[k] for k in GATE],1)
            if not np.isfinite(raw).all():
                raise ValueError("Missing validation scores")
            cuts = {}
            for tag,width in DURATIONS.items():
                arr = pool(raw,n,width)
                prob = expit(arr[:,:,0]).mean(1)
                # Same balanced FAR/FNR objective as V15, with a frozen view mix.
                types = softmax(arr[:,:,1:],axis=2).mean(1)
                cuts[tag] = select_cut(prob,types,vy,vd)
            write(dest/"consensus.json",dict(held=fold,sources=sources,seed=seed,gate=GATE,cuts=cuts))
            print("fit",sub,flush=True)


def change_lengths(raw,lengths,multiplier=2.5):
    """Reset only on an abrupt change relative to preceding score fluctuations."""
    if sum(lengths)!=len(raw) or min(lengths)<1 or not np.isfinite(raw).all():
        raise ValueError("Invalid stream")
    result = []
    start = 0
    for count in lengths:
        x = np.tanh(raw[start:start+count]*.25)
        delta = np.sqrt(np.mean(np.diff(x,axis=0)**2,axis=(1,2)))
        if len(delta)>10:
            prev = np.lib.stride_tricks.sliding_window_view(np.pad(delta,(51,0)),51)[:-1]
            # Expanding prefix uses only previously observed differences.
            ref = np.median(prev,axis=1)
            for j in range(10,min(51,len(delta))):
                ref[j] = np.median(delta[:j])
            cuts = np.flatnonzero(delta[10:]>multiplier*ref[10:].clip(.001))+11
            result.extend(np.diff(np.r_[0,cuts,count]).tolist())
        else:
            result.append(count)
        start += count
    return result


def decisions(raw,n,spec,cfg):
    if cfg["gate"]!=GATE or spec["keys"]!=POWER_KEYS:
        raise ValueError("Wrong input order")
    resets = change_lengths(raw,n)
    for name,width in dict(**DURATIONS,adapt12=51,adapt32=151).items():
        adaptive = name.startswith("adapt")
        arr = pool(raw,resets if adaptive else n,width)
        prob = expit(arr[:,[BANK.index(k) for k in GATE],0]).mean(1)
        if adaptive:
            # Reduce threshold variance by shrinking to the local and history fits.
            base = "uniform" if width==51 else "long"
            cut = np.mean([cfg["cuts"][k]["cut"] for k in (base,"local","history")])
        else:
            cut = cfg["cuts"][name]["cut"]
        gap = prob - cut
        t = softmax(arr[:,:len(POWER_KEYS),1:],axis=2)
        p = np.einsum("nvc,vc->nc",t,np.asarray(spec["type_w"]))
        yield name+"_power",gap,p
        yield name+"_mix",gap,.75*p+.25*t[:,BANK.index("frame")]


def evaluate(a):
    a.output.mkdir(parents=True,exist_ok=False)
    for fold in LOADS:
        x,y,d,n = main_data(a,[fold],"test")
        for seed in a.seeds:
            sub = Path(str(seed))/fold
            dest = a.output/sub
            dest.mkdir(parents=True)
            cfg = json.loads((a.runs/sub/"consensus.json").read_text())
            if cfg["seed"]!=seed or cfg["held"]!=fold or cfg["sources"]!=[j for j in LOADS if j!=fold]:
                raise ValueError("Unexpected fold")
            spec = v15(a,sub)["power"]
            raw = score_bank(x,a.base/sub,a.models/sub)
            pred = {"y":y}
            for prefix,order,ns in [("",np.arange(len(y)),n),
                                    ("stress_",block_order(len(y),seed),[len(y)])]:
                inv = np.argsort(order)
                for tag,gap,votes in decisions(raw[order],ns,spec,cfg):
                    key = prefix+tag
                    pred[key+"_gap"] = gap[inv]
                    pred[key+"_votes"] = votes[inv]
                    pred[key] = np.where(gap>=0,votes.argmax(1)+1,0)[inv]
            np.savez_compressed(dest/"predictions.npz",**pred)
            print("eval",sub,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["fit","evaluate"])
    p.add_argument("--cache",type=Path,default=Path("local_data/c2_v11"))
    p.add_argument("--extra",type=Path,default=Path("local_data/c2_v15"))
    p.add_argument("--profile",type=Path,default=Path("local_data/c2_v16"))
    p.add_argument("--base",type=Path,default=Path("moment_models"))
    p.add_argument("--scores",type=Path,default=Path("local_data/joint"))
    p.add_argument("--models",type=Path,default=Path("profile_models"))
    p.add_argument("--runs",type=Path,default=Path("consensus_models"))
    p.add_argument("--output",type=Path,default=Path("local_runs/c2_consensus_checked"))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    a = p.parse_args()
    a.kpi_only = False
    (fit if a.action=="fit" else evaluate)(a)
