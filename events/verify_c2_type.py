"""Independent metrics for fixed-alarm Stage 2 experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from c2_packet import LOADS


def score(y, alarm, kind):
    jam = y>0
    pred = np.where(alarm,kind,0)
    fp = int((alarm & ~jam).sum())
    fn = int((~alarm & jam).sum())
    wrong = int((alarm & jam & (kind!=y)).sum())
    if fp+fn+wrong != (y!=pred).sum():
        raise ValueError("Miscounted errors")
    return dict(alarm_f1=f1_score(jam,alarm),far=fp/(~jam).sum(),fnr=fn/jam.sum(),
                type_mf1=f1_score(y[jam],kind[jam],average="macro",labels=range(1,7)),
                e2e_mf1=f1_score(y,pred,average="macro",labels=range(7)),e2e_acc=(y==pred).mean(),
                fp=fp,fn=fn,wrong_type=wrong,
                perfect_alarm_mf1=f1_score(y,jam*kind,average="macro",labels=range(7)))


def verify(a):
    rows,conf = [],[]
    for fold in LOADS:
        for seed in (42,43,44):
            root = a.controls/str(seed)/fold
            for part in ("val","test"):
                metrics = json.loads((root/(part+".json")).read_text())
                with np.load(root/(part+".npz")) as data:
                    y,d,prob = data["y"],data["domain"],data["alarm_prob"]
                    expected = a.labels/("fold_"+fold)/(part+"_data")
                    np.testing.assert_array_equal(y,np.load(expected/(part+"_y.npy")))
                    np.testing.assert_array_equal(d,np.load(expected/(part+"_y_bg.npy")))
                    if not ((prob>=0)&(prob<=1)).all():
                        raise ValueError("Invalid alarm score")
                    if part=="test":
                        with np.load(a.runs/"tic"/str(seed)/fold/"predictions.npz") as old:
                            np.testing.assert_array_equal(prob,old["alarm_prob"])
                            np.testing.assert_array_equal(data["original"],old["type_pred"])
                    for method in ("original","centroid","equal_mix"):
                        kind = data[method]
                        if not np.isin(kind,range(1,7)).all():
                            raise ValueError("Invalid type")
                        row = score(y,prob>=.5,kind)
                        for name,value in metrics[method].items():
                            np.testing.assert_allclose(row[name],value,rtol=0,atol=1e-10)
                        rows.append(dict(part=part,fold=fold,seed=seed,method=method,**row))
                        cm = confusion_matrix(y,kind*(prob>=.5),labels=range(7))
                        for c,line in enumerate(cm):
                            conf.append([part,fold,seed,method,c,*line])
    df = pd.DataFrame(rows)
    cols = ["alarm_f1","far","fnr","type_mf1","e2e_mf1","e2e_acc","fp","fn","wrong_type","perfect_alarm_mf1"]
    byseed = df.groupby(["part","method","seed"])[cols].mean()
    summary = byseed.groupby(level=[0,1]).mean()
    summary["sd"] = byseed.e2e_mf1.groupby(level=[0,1]).std()
    byload = df.groupby(["part","method","fold"])[cols].mean()
    a.out.mkdir(parents=True,exist_ok=False)
    df.to_csv(a.out/"scores.csv",index=False)
    byseed.to_csv(a.out/"by_seed.csv")
    byload.to_csv(a.out/"by_load.csv")
    summary.to_csv(a.out/"summary.csv")
    pd.DataFrame(conf,columns=["part","fold","seed","method","actual"]+
                 ["pred_"+str(i) for i in range(7)]).to_csv(a.out/"confusions.csv",index=False)
    print(summary[["e2e_mf1","sd","type_mf1","perfect_alarm_mf1"]].round(5))
    print(byload.loc["test"][["e2e_mf1","type_mf1","fp","fn","wrong_type"]].round(4))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls",type=Path,required=True)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--labels",type=Path,default=Path("local_data/C2"))
    p.add_argument("--out",type=Path,required=True)
    verify(p.parse_args())
