"""Exploratory V17 fusion. Report both mean single-model and across-seed ensemble scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score, confusion_matrix

from c2_events import (BANK, KEYS, LOADS, WIDTHS, block_order, change_lengths, event_scores,
                       load, main_data, pool, predict, score_bank, v15)
from verify_c2_moments import TARGET, independent_f1

MODES = (*WIDTHS, "rare")
CONFIGS = ("v16","type_only","gate_only","fusion")


def infer(raw,extra,n,spec,cfg,old,mode):
    if not np.isfinite(raw).all() or not np.isfinite(extra).all() or len(extra)!=len(raw):
        raise ValueError("Invalid event scores")
    # Less frequent resets, with exactly the same maximum span as V16 long.
    if mode=="rare":
        n = change_lengths(raw,n,multiplier=3.5)
        mode = "long"
    gaps,votes = predict(raw,extra,n,spec,cfg,old,mode)
    lengths = change_lengths(raw,n) if mode=="adapt" else n
    pooled = pool(raw,lengths,WIDTHS[mode])
    evidence = np.minimum(pooled[:,BANK.index("timing"),0],pooled[:,BANK.index("tails"),0])
    # Retain baseline alarms; require both auxiliary margins to exceed log(2).
    # Convert to sigmoid scale for averaging, not calibrated probabilities.
    from scipy.special import expit
    backup = expit(evidence)-2/3
    fused = np.maximum(gaps["base"],backup)
    dual = softmax(pooled[:,BANK.index("dual_a"),1:],axis=1)
    kind = .75*votes["reply"]+.25*dual
    return {"v16":(gaps["base"],votes["base"]), "type_only":(gaps["base"],kind),
            "gate_only":(fused,votes["base"]), "fusion":(fused,kind)}


def configs(a,sub):
    cfg = json.loads((a.runs/sub/"events.json").read_text())
    old = json.loads((a.consensus/sub/"consensus.json").read_text())
    for p in (cfg,old):
        if (str(p["seed"])!=sub.parent.name or p["held"]!=sub.name or
                p["sources"]!=[j for j in LOADS if j!=sub.name]):
            raise ValueError("Incorrect split")
    return v15(a,sub)["power"],cfg,old


def aggregate(pairs,method):
    gaps,votes = (np.stack(arr) for arr in zip(*pairs))
    if method=="ensemble":
        return gaps.mean(0),votes.mean(0)
    if method=="median":
        return np.median(gaps,0),votes.mean(0)
    if method=="log_pool":
        return np.median(gaps,0),softmax(np.log(votes.clip(1e-12)).mean(0),axis=1)
    raise ValueError("Unknown ensemble")


def evaluate(a):
    a.output.mkdir(parents=True,exist_ok=False)
    rows,matrices = [],[]
    def record(y,fold,seed,prefix,mode,variant,gap,t):
        if not np.isfinite(gap).all() or (t<0).any():
            raise ValueError("Invalid decisions")
        np.testing.assert_allclose(t.sum(1),1,atol=1e-6)
        jam = y!=0
        kind = t.argmax(1)+1
        p = np.where(gap>=0,kind,0)
        ids = [seed,fold,prefix+mode,variant]
        results = []
        for u,v,avg in [(jam,p>0,"binary"),(y[jam],kind[jam],"macro"),(y,p,"macro")]:
            val = independent_f1(u,v,average=avg)
            if variant=="fusion":
                np.testing.assert_allclose(val,f1_score(u,v,average=avg),atol=1e-12,rtol=0)
            results.append(val)
        rows.append(ids+results+[(p[~jam]>0).mean(),(p[jam]==0).mean()])
        cm = confusion_matrix(y,p,labels=np.arange(7))
        matrices.extend([ids+[c,*row] for c,row in enumerate(cm)])
        return p

    for i,fold in enumerate(LOADS):
        n = []
        x,y,d = load(a.events,[fold],"test",KEYS,n)
        test = a.labels/("fold_"+fold)/"test_data"
        np.testing.assert_array_equal(y,np.load(test/"test_y.npy"))
        np.testing.assert_array_equal(np.full_like(y,i),np.load(test/"test_y_bg.npy"))
        if a.bank is None:
            orig,yo,do,no = main_data(a,[fold],"test")
            for u,v in [(yo,y),(do,d),(no,n)]:
                np.testing.assert_array_equal(u,v)
        combined = {}
        for seed in a.seeds:
            sub = Path(str(seed))/fold
            params = configs(a,sub)
            extra = event_scores(x,a.runs/sub)
            if a.bank is None:
                raw = score_bank(orig,a.base/sub,a.models/sub)
            else:
                raw = np.load(a.bank/sub/"raw.npy")
                np.testing.assert_array_equal(n,np.load(a.bank/sub/"lengths.npy"))
            with np.load(a.previous/sub/"predictions.npz") as z:
                before = dict(z)
            np.testing.assert_array_equal(y,before["y"])
            # All ensemble members see the same permutation in the stress test.
            for prefix,order,ns in [("",np.arange(len(y)),n),("stress_",block_order(len(y),42),[len(y)])]:
                inv = np.argsort(order)
                for mode in MODES:
                    out = infer(raw[order],extra[order],ns,*params,mode)
                    for variant,(gap,t) in out.items():
                        gap,t = gap[inv],t[inv]
                        if not prefix and variant=="v16" and mode!="rare":
                            key = ("adapt32" if mode=="adapt" else mode)+"_mix"
                            np.testing.assert_allclose(gap,before[key+"_gap"],atol=1e-7)
                            np.testing.assert_allclose(t,before[key+"_votes"],atol=1e-7)
                        record(y,fold,str(seed),prefix,mode,variant,gap,t)
                        combined.setdefault((prefix,mode,variant),[]).append((gap,t))
            print("checked",sub,flush=True)
        for (prefix,mode,variant),pairs in combined.items():
            for method in ("ensemble","median","log_pool"):
                g,t = aggregate(pairs,method)
                record(y,fold,method,prefix,mode,variant,g,t)
    idx = ["duration","variant"]
    ids = ["seed","fold"]+idx
    cols = ["alarm","type_f1","e2e","far","fnr"]
    df = pd.DataFrame(rows,columns=ids+cols)
    if df.duplicated(ids).any():
        raise ValueError("Repeated seed")
    df.to_csv(a.output/"scores.csv",index=False)
    df["model"] = np.where(df.seed.str.isnumeric(),"single_mean",df.seed)
    idx = ["model"]+idx
    byseed = df.groupby(idx+["seed"])[cols].mean()
    main = byseed.groupby(level=[0,1,2]).mean()
    main["seed_std"] = byseed.e2e.groupby(level=[0,1,2]).std()
    main = main.join(df.pivot_table(index=idx,columns="fold",values="e2e")[list(LOADS)])
    main.to_csv(a.output/"summary.csv")
    main[list(TARGET)].subtract(pd.Series(TARGET),axis=1).to_csv(a.output/"gap_vs_paper.csv")
    df.groupby(idx+["fold"])[cols].mean().to_csv(a.output/"by_load.csv")
    pd.DataFrame(matrices,columns=ids+["actual"]+[f"pred_{k}" for k in range(7)]).to_csv(
        a.output/"confusions.csv",index=False)
    print(main.xs("fusion",level=2).loc[(slice(None),["rare","long","stress_rare"]),:].round(6).to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key,default in dict(cache="local_data/c2_v11",extra="local_data/c2_v15",
            profile="local_data/c2_v16",events="local_data/c2_v17",base="moment_models",
            labels="local_data/C2",models="profile_models",consensus="consensus_models",
            runs="event_models",output="local_runs/c2_fusion_checked",
            previous="local_runs/c2_consensus_checked").items():
        p.add_argument("--"+key,type=Path,default=Path(default))
    p.add_argument("--bank",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    a = p.parse_args()
    a.kpi_only = False
    evaluate(a)
