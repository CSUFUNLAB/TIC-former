"""Recompute predictions before comparing to final manuscript Table IV."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from c2_packet import LOADS

from ticformer.study_names import NAMES


def targets(path):
    block = path.read_text(encoding="utf-8").split("label{tab:protocol_dg_placeholder}")[1]
    block = block.split("end{tabular")[0]
    result = {}
    for line in block.splitlines():
        name = line.split("&")[0].strip()
        if name in NAMES.values():
            numbers = [float(s) for s in re.findall(r"\$(0\.\d+)",line)]
            if len(numbers)!=7 or name in result:
                raise ValueError("Unexpected table layout")
            result[name] = numbers
    if set(result)!=set(NAMES.values()):
        raise ValueError("Missing paper method")
    return result


def check(a):
    paper = targets(a.paper)
    rows, matrices = [],[]
    config = None
    names = {k:v for k,v in NAMES.items() if k in a.methods or
             (k=="calibrated" and "transformer" in a.methods)}
    if not names or len(set(a.methods))!=len(a.methods):
        raise ValueError("Expected a nonempty list of distinct training methods")
    for method in names:
        if method=="calibrated":
            continue
        for seed in a.seeds:
            for j,fold in enumerate(LOADS):
                root = a.runs/method/str(seed)/fold
                cfg = json.loads((root/"config.json").read_text())
                if (cfg.pop("method"),cfg.pop("seed"),cfg.pop("held"))!=(method,seed,fold):
                    raise ValueError("Wrong experiment metadata")
                if config is None:
                    config = cfg
                if config!=cfg:
                    raise ValueError("Inconsistent budgets or data")
                val = json.loads((root/"validation.json").read_text())
                best = np.argmax([e["e2e_mf1"] for e in val["history"]])+1
                if best!=val["best_epoch"] or not (root/"best.pth").is_file():
                    raise ValueError("Checkpoint selection error")
                scores = json.loads((root/"metrics.json").read_text())
                with np.load(root/"predictions.npz",allow_pickle=False) as z:
                    y,d,prob,kind = (z[k] for k in ("y","domain","alarm_prob","type_pred"))
                test = a.labels/("fold_"+fold)/"test_data"
                np.testing.assert_array_equal(y,np.load(test/"test_y.npy"))
                np.testing.assert_array_equal(d,np.load(test/"test_y_bg.npy"))
                if (set(d)!={j} or not np.isin(kind,range(1,7)).all() or
                        not ((prob>=0)&(prob<=1)).all() or prob.shape!=y.shape or kind.shape!=y.shape):
                    raise ValueError("Bad prediction")
                jam = y>0
                for key in ([method,"calibrated"] if method=="transformer" else [method]):
                    cut = val["source_cut"] if key=="calibrated" else .5
                    if not 0<=cut<=1:
                        raise ValueError("Bad cutoff")
                    pred = np.where(prob>=cut,kind,0)
                    metrics = dict(alarm_f1=f1_score(jam,pred>0),far=(pred[~jam]>0).mean(),
                        fnr=(pred[jam]==0).mean(),type_mf1=f1_score(y[jam],kind[jam],average="macro"),
                        e2e_mf1=f1_score(y,pred,average="macro"),e2e_acc=(y==pred).mean())
                    for name,v in metrics.items():
                        np.testing.assert_allclose(v,scores[key][name],atol=1e-10,rtol=0)
                    rows.append(dict(method=NAMES[key],fold=fold,seed=seed,best_epoch=best,
                        source_val=val["history"][best-1]["e2e_mf1"],
                        epochs=len(val["history"]),threshold=cut,**metrics))
                    for c,line in enumerate(confusion_matrix(y,pred,labels=range(7))):
                        matrices.append([NAMES[key],fold,seed,c,*line])
    df = pd.DataFrame(rows)
    if df.duplicated(["method","fold","seed"]).any() or len(df)!=len(names)*4*len(a.seeds):
        raise ValueError("Invalid run grid")
    cols = list(metrics)
    byseed = df.groupby(["method","seed"])[cols].mean()
    main = byseed.groupby(level=0).mean().reindex(names.values())
    main["source_val"] = df.groupby("method").source_val.mean()
    main["seed_sd"] = byseed.e2e_mf1.groupby(level=0).std()
    main = main.join(df.pivot_table(index="method",columns="fold",values="e2e_mf1")[list(LOADS)])
    for i,m in enumerate(["alarm_f1","type_mf1",*LOADS,"e2e_mf1"]):
        main["paper_"+m] = [paper[k][i] for k in main.index]
        main["delta_"+m] = main[m]-main["paper_"+m]
    main["within_002"] = main.delta_e2e_mf1.abs()<=.02
    a.out.mkdir(parents=True,exist_ok=False)
    df.to_csv(a.out/"scores.csv",index=False)
    byseed.to_csv(a.out/"by_seed.csv")
    df.groupby(["method","fold"])[cols].mean().to_csv(a.out/"by_load.csv")
    pd.DataFrame(matrices,columns=["method","fold","seed","actual"]+
                 [f"pred_{i}" for i in range(7)]).to_csv(a.out/"confusions.csv",index=False)
    main.to_csv(a.out/"summary.csv")
    print("Checked",len(df),"scores;",main.within_002.sum(),"within 0.02")
    print(main[["alarm_f1","type_mf1","e2e_mf1","seed_sd","paper_e2e_mf1","delta_e2e_mf1","far","fnr"]].round(5).to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paper",type=Path,required=True)
    p.add_argument("--runs",type=Path,default=Path("local_runs/c2_baselines_v18"))
    p.add_argument("--labels",type=Path,default=Path("local_data/C2"))
    p.add_argument("--out",type=Path,default=Path("local_runs/c2_baselines_v18_checked"))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    trainable = [key for key in NAMES if key!="calibrated"]
    p.add_argument("--methods",nargs="+",choices=trainable)
    p.add_argument("--include-tic",action="store_true",help="Include compact TIC in the full comparison")
    a=p.parse_args()
    if a.methods is None:
        a.methods = [m for m in trainable if m!="tic" or a.include_tic]
    elif a.include_tic and "tic" not in a.methods:
        a.methods.append("tic")
    check(a)
