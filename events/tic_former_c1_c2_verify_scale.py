"""Independently verify validation choices and report calibrated test metrics."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from c2_packet import LOADS
from verify_c2_baselines import NAMES
from verify_c2_type import score


def decision(logits):
    return logits[:,1]>=logits[:,0],logits[:,2:].argmax(1)+1


def main():
    runs = Path("local_runs")
    rows = []
    load_rows = []
    for folder in ("c1_v21","c2_v21","c2_v21_time"):
        c1 = folder=="c1_v21"
        records = pd.read_csv(runs/(folder+"_checked")/("by_seed.csv" if c1 else "scores.csv"))
        for method in (("tic","timesnet") if c1 else ("tic","coral")):
            for seed in [42,43,44]:
                for fold in (["all"] if c1 else LOADS):
                    sub = Path(folder)/method/str(seed)/fold
                    root = runs/"v21_scale"/sub
                    source = Path("local_data/C1") if c1 else Path("local_data/C2")/("fold_"+fold)
                    yv = np.load(source/"val_data"/"val_y.npy")
                    cfg = json.loads((root/"selection.json").read_text())
                    scores = []
                    with np.load(root/"val.npz") as z:
                        for alpha in cfg["grid"]:
                            alarm,kind = decision(z["prior"]+alpha*z["residual"])
                            scores.append(f1_score(yv,alarm*kind,average="macro"))
                    np.testing.assert_allclose(scores,cfg["validation"],atol=1e-9,rtol=0)
                    best = cfg["grid"][int(np.argmax(scores))]
                    if best!=cfg["alpha"]:
                        raise ValueError("Selection mismatch")
                    with np.load(root/"test.npz") as z:
                        y,d = z["y"],z["domain"]
                        np.testing.assert_array_equal(y,np.load(source/"test_data"/"test_y.npy"))
                        np.testing.assert_array_equal(d,np.load(source/"test_data"/"test_y_bg.npy"))
                        alarm,kind = decision(z["prior"]+best*z["residual"])
                        base = score(y,*decision(z["prior"]+z["residual"]))
                    ref = records[(records.method==NAMES[method])&(records.seed==seed)]
                    if not c1:
                        ref = ref[ref.fold==fold]
                    np.testing.assert_allclose(base["e2e_mf1"],ref.e2e_mf1.item(),atol=1e-9,rtol=0)
                    meta = dict(experiment=folder,method=NAMES[method],seed=seed,alpha=best)
                    rows.append(dict(**meta,fold=fold,validation=max(scores),**score(y,alarm,kind)))
                    for j in np.unique(d):
                        ix=d==j
                        load_rows.append(dict(**meta,fold=LOADS[j],**score(y[ix],alarm[ix],kind[ix])))
    out = runs/"v21_scale_checked"
    df = pd.DataFrame(rows)
    assert len(df)==54
    cols=["e2e_mf1","alarm_f1","type_mf1","far","fnr"]
    idx=["experiment","method"]
    byseed=df.groupby(idx+["seed"])[cols].mean()
    summary=byseed.groupby(level=[0,1]).mean()
    summary["seed_sd"]=byseed.e2e_mf1.groupby(level=[0,1]).std()
    summary["prior_only_count"]=df.alpha.eq(0).groupby([df.experiment,df.method]).sum()
    summary["total"]=df.groupby(idx).size()
    out.mkdir(exist_ok=False)
    df.to_csv(out/"scores.csv",index=False)
    pd.DataFrame(load_rows).groupby(idx+["fold"])[cols].mean().to_csv(out/"by_load.csv")
    byseed.to_csv(out/"by_seed.csv")
    summary.to_csv(out/"summary.csv")
    print(summary.round(5).to_string())


if __name__=="__main__":
    main()
