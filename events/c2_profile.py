"""Offline V16: augment frozen V15 projections with source-calibrated frame views."""
import argparse
import json
from pathlib import Path

import numpy as np
from c2_packet import LOADS, load, prepare, write
from c2_history import groups, read, fit_view, raw_scores, domain_check
from c2_joint_data import sequences
from c2_moments import read_new
from ticformer.c2_moments import POWER
from ticformer.c2_profile import KEYS, local
from ticformer.c2_history import calibrate, apply, smooth, block_order

BASE = groups(False)["extended"]
OOF_KEYS = list(dict.fromkeys(k for seq in groups(False).values() for k in seq))
POWER_KEYS = BASE + list(POWER)
BANK = POWER_KEYS + list(KEYS)
PLANS = {"profile": list(KEYS), "size": BASE+list(KEYS[:4]),
         "signal": BASE+list(KEYS[4:]), "full": BANK, "full_2s": BANK}
PAIRS = {"v15":("baseline","power"), "alarm":("full","power"),
         "type":("baseline","full"), "size_alarm":("size","power"),
         "signal_alarm":("signal","power")}


def main_data(a, domains, part):
    n = []
    x,y,d = load(a.profile, domains, part, KEYS, n)
    if part == "test":
        old,yo,do,no = read(a,domains,part)
        x.update(old)
        for u,v in ((yo,y),(do,d),(no,n)):
            np.testing.assert_array_equal(u,v)
    extra,ye,de,ne = read_new(a,domains,part)
    for u,v in ((ye,y),(de,d),(ne,n)):
        np.testing.assert_array_equal(u,v)
    x.update({k:extra[k] for k in POWER})
    return x,y,d,n


def v15(a,sub):
    cfg = json.loads((a.base/sub/"moments.json").read_text())
    if (str(cfg["seed"])!=sub.parent.name or cfg["held"]!=sub.name or
        cfg["sources"]!=[s for s in LOADS if s!=sub.name]):
        raise ValueError("Base split mismatch")
    return cfg["models"]["extended"]


def train(a):
    a.runs.mkdir(parents=True,exist_ok=False)
    for fold in LOADS:
        sources = [s for s in LOADS if s!=fold]
        x,y,d,_ = main_data(a,sources,"train")
        v,vy,vd,n = main_data(a,sources,"val")
        domain_check(d,vd,LOADS.index(fold))
        for seed in a.seeds:
            sub = Path(str(seed))/fold
            dest = a.runs/sub
            dest.mkdir(parents=True)
            specs = v15(a,sub)
            with np.load(a.scores/sub/"val.npz",allow_pickle=False) as z:
                for k,t in [("y",vy),("d",vd),("lengths",n)]:
                    np.testing.assert_array_equal(z[k],t)
                if z["bank"].shape!=(len(vy),len(BASE),7):
                    raise ValueError("Expected extended V14 source scores")
                bank = dict(zip(OOF_KEYS,z["bank"].transpose(1,0,2)))
            ids = np.arange(seed%3,len(y),3)
            for j,k in enumerate(POWER+KEYS):
                state = seed+102+j if k in POWER else seed+200+j
                out = np.full((len(vy),7),np.nan,np.float32)
                for hold in np.unique(d):
                    tr = ids[d[ids]!=hold]
                    va = vd==hold
                    p = fit_view(x[k][tr],y[tr],d[tr],state,False,prototypes=True)
                    out[va] = raw_scores(v[k][va],p)[:,:7]
                bank[k] = out
                p = fit_view(x[k][ids],y[ids],d[ids],state,False,prototypes=True)
                if k in POWER:
                    with np.load(a.base/sub/(k+".npz")) as old:
                        for key,array in p.items():
                            np.testing.assert_allclose(array,old[key],atol=1e-7)
                else:
                    np.savez_compressed(dest/(k+".npz"),**p)
            pooled = {k:smooth(z,n) for k,z in bank.items()}
            models = {}
            for tag,keys in dict(baseline=BASE,power=POWER_KEYS,**PLANS).items():
                features = bank if tag.endswith("_2s") else pooled
                cfg = calibrate(np.stack([features[k] for k in keys],1),vy,vd,"history")
                if tag in ("baseline","power"):
                    for key in ("cut","alarm_w","type_w"):
                        np.testing.assert_allclose(cfg[key],specs[tag][key],atol=1e-6)
                models[tag] = dict(keys=keys,**cfg)
            write(dest/"profile.json",dict(held=fold,sources=sources,seed=seed,models=models))
            print("fit",sub,flush=True)


def score_bank(x,base,root):
    return np.concatenate([sequences(x,POWER_KEYS,base),sequences(x,KEYS,root)],1)


def decisions(raw,lengths,models):
    pooled = smooth(raw,lengths)
    results = {}
    for tag,cfg in models.items():
        features = raw if tag.endswith("_2s") else pooled
        results[tag] = apply(features[:,[BANK.index(k) for k in cfg["keys"]]],cfg,"history")
    for tag,(alarm,kind) in PAIRS.items():
        results[tag] = results[alarm][0],results[kind][1]
    return results


def evaluate(a):
    a.output.mkdir(parents=True,exist_ok=False)
    for fold in LOADS:
        x,y,d,n = main_data(a,[fold],"test")
        for seed in a.seeds:
            sub = Path(str(seed))/fold
            dest = a.output/sub
            dest.mkdir(parents=True)
            cfg = json.loads((a.runs/sub/"profile.json").read_text())
            if cfg["held"]!=fold or cfg["seed"]!=seed or cfg["sources"]!=[s for s in LOADS if s!=fold]:
                raise ValueError("Wrong split")
            v15(a,sub)
            bank = score_bank(x,a.base/sub,a.runs/sub)
            results = decisions(bank,n,cfg["models"])
            order = block_order(len(y),seed)
            inv = np.argsort(order)
            stress = decisions(bank[order],[len(y)],cfg["models"])
            results.update({"stress_"+k:(g[inv],v[inv]) for k,(g,v) in stress.items() if k!="full_2s"})
            pred = {"y":y}
            for tag,(gap,votes) in results.items():
                pred[tag+"_gap"] = gap
                pred[tag+"_votes"] = votes
                pred[tag] = np.where(gap>=0,votes.argmax(1)+1,0)
            np.savez_compressed(dest/"predictions.npz",**pred)
            print("eval",sub,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","fit","evaluate"])
    p.add_argument("--cache",type=Path,default=Path("local_data/c2_v11"))
    p.add_argument("--extra",type=Path,default=Path("local_data/c2_v15"))
    p.add_argument("--profile",type=Path,default=Path("local_data/c2_v16"))
    p.add_argument("--data",type=Path)
    p.add_argument("--capture",type=Path,default=Path("local_data/capture16"))
    p.add_argument("--base",type=Path,default=Path("moment_models"))
    p.add_argument("--scores",type=Path,default=Path("local_data/joint"))
    p.add_argument("--runs",type=Path,default=Path("profile_models"))
    p.add_argument("--output",type=Path,default=Path("local_runs/c2_v16_checked"))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    a = p.parse_args()
    a.kpi_only = False
    if a.action=="prepare":
        if not a.data:
            p.error("CSV directory required")
        a.cache = a.profile
        prepare(a,local)
    else:
        (train if a.action=="fit" else evaluate)(a)
