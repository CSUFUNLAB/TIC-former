"""Rebuild event features from saved projections, audit folds and score the no-net control."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tic_former_c1_c2_prepare import LOADS, KEYS, features, read_all, sequence
from verify_c2_type import score


def check_fold(root,protocol,held,part,states):
    fold = LOADS[held] if held is not None else "all"
    outer = set(range(4)) - {held}
    base = root/"v21"/protocol
    folder = base/fold
    meta = json.loads((folder/"metadata.json").read_text())
    assert meta["sources"]==[LOADS[i] for i in sorted(outer)]
    plan = meta["partitions"][part]["plan"]
    with np.load(folder/(part+".npz")) as z:
        seq,y,d,n = z["x"],z["y"],z["d"],z["lengths"]
    target = root/protocol
    if protocol=="C2":
        target = target/("fold_"+fold)
    for name,value in [("y",y),("y_bg",d)]:
        np.testing.assert_array_equal(value,np.load(target/(part+"_data")/(part+"_"+name+".npy")))
    full = protocol=="C1" or part=="test"
    expect = {held} if protocol=="C2" and part=="test" else outer
    if set(d)!=expect:
        raise ValueError("Wrong load set")
    data,labels,domains,sizes = read_all(root,protocol,part,[LOADS[j] for j in sorted(expect)])
    for old,rebuilt in [(y,labels),(d,domains),(n,sizes)]:
        np.testing.assert_array_equal(old,rebuilt)
    done = np.zeros(len(y),int)
    raw = np.zeros((len(y),36),np.float32)
    for ids,valid in plan:
        if full:
            if valid is not None or set(ids)!=outer:
                raise ValueError("Invalid full fit")
            mask = np.ones(len(d),bool)
        else:
            if valid not in outer or set(ids)!=outer-{valid}:
                raise ValueError("Non-independent source evidence")
            mask = d==valid
        done[mask] += 1
        key = "".join(map(str,ids))
        if key not in states:
            states[key] = {}
            for k in KEYS:
                with np.load(base/"models"/key/(k+".npz")) as model:
                    states[key][k] = dict(model)
        raw[mask] = features({k:v[mask] for k,v in data.items()},states[key])
    np.testing.assert_array_equal(done,1)
    np.testing.assert_allclose(seq,sequence(raw,n),rtol=0,atol=1e-6)
    return seq,y,d


def main():
    root = Path("local_data")
    out = Path("local_runs/v21_prior_checked")
    out.mkdir(parents=True,exist_ok=False)
    rows = []
    audit = []
    for protocol in ["C1","C2"]:
        states = {}
        for held in ([None] if protocol=="C1" else range(4)):
            for part in ["train","val","test"]:
                x,y,d=check_fold(root,protocol,held,part,states)
                audit.append(dict(protocol=protocol,held=held,part=part,n=len(y)))
                if part!="test":
                    continue
                z=x.mean(1)
                gap=.65*np.minimum(z[:,0],z[:,2])+.35*z[:,1]
                kinds=z[:,6:].reshape(-1,5,6).mean(1).argmax(1)+1
                if protocol=="C1":
                    rows.append(dict(protocol=protocol,fold="all",**score(y,gap>=0,kinds)))
                for domain in sorted(set(d)):
                    m=d==domain
                    rows.append(dict(protocol=protocol,fold=LOADS[domain],
                                     **score(y[m],gap[m]>=0,kinds[m])))
                np.savez_compressed(out/(protocol+("_"+LOADS[held] if held is not None else "")+".npz"),
                                    y=y,domain=d,gap=gap,kind=kinds)
                print(protocol,held,len(y),"replayed",flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/"by_load.csv",index=False)
    pd.DataFrame(audit).to_csv(out/"partitions.csv",index=False)
    metric=["alarm_f1","type_mf1","e2e_mf1","e2e_acc","far","fnr"]
    pooled=df[(df.fold=="all")|(df.protocol=="C2")].groupby("protocol")[metric].mean()
    pooled.to_csv(out/"summary.csv")
    print(pooled.round(5))


if __name__=="__main__":
    main()
