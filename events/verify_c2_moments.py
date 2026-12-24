"""Check all decisions, compute the three paper metrics and report the individual load gaps."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,confusion_matrix
from c2_moments import LOADS,plans,variants
from ticformer.metrics import f1_score as independent_f1

TARGET=dict(alarm=.957,type_f1=.887,e2e=.858,bg2M=.863,bg10M=.902,bg20M=.793,bg35M=.875)


def verify(a):
    rows=[]
    matrices=[]
    for seed in a.seeds:
        for i,fold in enumerate(LOADS):
            sub=Path(str(seed))/fold
            root=a.runs/sub
            cfg=json.loads((root/"moments.json").read_text())
            if cfg["held"]!=fold or cfg["seed"]!=seed or cfg["sources"]!=[f for f in LOADS if f!=fold]:
                raise ValueError("Incorrect projection metadata")
            with np.load(a.output/sub/"predictions.npz",allow_pickle=False) as z:
                pred=dict(z)
            y=pred["y"]
            if a.previous:
                with np.load(a.previous/sub/"predictions.npz",allow_pickle=False) as prev:
                    for key in prev.files:
                        np.testing.assert_allclose(prev[key],pred[key],atol=1e-10,rtol=0)
            jam=y!=0
            if set(y)!=set(range(7)):
                raise ValueError("Missing class")
            if a.data:
                test=a.data/("fold_"+fold)/"test_data"
                np.testing.assert_array_equal(y,np.load(test/"test_y.npy"))
                np.testing.assert_array_equal(np.full_like(y,i),np.load(test/"test_y_bg.npy"))
            if a.v12:
                with np.load(a.v12/sub/"predictions.npz",allow_pickle=False) as old:
                    np.testing.assert_array_equal(y,old["y"])
                    for mode in plans(a.kpi_only):
                        for before,after in [("baseline","history"),("base_2s","baseline"),("stress_baseline","stress_history")]:
                            np.testing.assert_array_equal(pred[mode+"_"+before],old[mode+"_"+after])
            for mode,specs in plans(a.kpi_only).items():
                pairs=variants(mode)
                stress=["stress_baseline","stress_all","stress_type_only"]
                if mode=="extended":
                    stress+=["stress_power","stress_power_type_only"]
                for tag in list(specs)+list(pairs)+stress:
                    stem=tag[7:] if tag.startswith("stress_") else tag
                    if stem in pairs:
                        prefix=mode+("_stress_" if tag.startswith("stress_") else "_")
                        gate,kind=pairs[stem]
                        np.testing.assert_array_equal(pred[prefix+stem+"_gap"],pred[prefix+gate+"_gap"])
                        np.testing.assert_array_equal(pred[prefix+stem+"_votes"],pred[prefix+kind+"_votes"])
                        stem=kind
                    cfg0=cfg["models"][mode][stem]
                    if cfg0["keys"]!=specs[stem]:
                        raise ValueError("Wrong feature groups")
                    for w in ["alarm_w","type_w"]:
                        weights=np.asarray(cfg0[w])
                        if np.min(weights)<-1e-8:
                            raise ValueError("Invalid model weights")
                        np.testing.assert_allclose(weights.sum(0),1,atol=1e-8)
                    key=mode+"_"+tag
                    gap,votes=pred[key+"_gap"],pred[key+"_votes"]
                    if not np.isfinite(gap).all() or not np.isfinite(votes).all():
                        raise ValueError("Invalid scores")
                    kind=votes.argmax(1)+1
                    p=np.where(gap>=0,kind,0)
                    np.testing.assert_array_equal(p,pred[key])
                    metrics=[]
                    for t,q,avg in [(jam,p>0,"binary"),(y[jam],kind[jam],"macro"),(y,p,"macro")]:
                        score=f1_score(t,q,average=avg)
                        np.testing.assert_allclose(score,independent_f1(t,q,average=avg),atol=1e-12,rtol=0)
                        metrics.append(score)
                    rows.append([seed,fold,mode,tag,*metrics,(p[~jam]>0).mean(),(p[jam]==0).mean()])
                    for c,counts in enumerate(confusion_matrix(y,p,labels=range(7))):
                        matrices.append([seed,fold,mode,tag,c,*counts])
    ids=["seed","fold","mode","variant"]
    df=pd.DataFrame(rows,columns=ids+["alarm","type_f1","e2e","far","fnr"])
    if df.duplicated(ids).any():
        raise ValueError("Repeated score")
    df.to_csv(a.output/"scores.csv",index=False)
    idx=["mode","variant"]
    columns=["alarm","type_f1","e2e","far","fnr"]
    byseed=df.groupby(idx+["seed"])[columns].mean()
    main=byseed.groupby(level=[0,1]).mean()
    main["seed_std"]=byseed.e2e.groupby(level=[0,1]).std()
    main=main.join(df.pivot_table(index=idx,columns="fold",values="e2e")[list(LOADS)])
    main.to_csv(a.output/"summary.csv")
    main[list(TARGET)].subtract(pd.Series(TARGET),axis=1).to_csv(a.output/"gap_vs_paper.csv")
    df.groupby(idx+["fold"])[columns].mean().to_csv(a.output/"by_load.csv")
    pd.DataFrame(matrices,columns=ids+["actual"]+[f"pred_{k}" for k in range(7)]).to_csv(a.output/"confusions.csv",index=False)
    print("Verified",len(df),"scores. Independent split:",bool(a.data),"V12 replay:",bool(a.v12))
    print(main.round(5).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("moment_models"))
    p.add_argument("--output",type=Path,default=Path("local_runs/c2_v15_checked"))
    p.add_argument("--previous",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--v12",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--kpi-only",action="store_true")
    verify(p.parse_args())
