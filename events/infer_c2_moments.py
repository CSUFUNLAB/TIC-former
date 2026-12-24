"""V15 portable inference on one time-ordered recording, without labels."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import BASE24_FEATURES
from c2_align import features
from c2_moments import plans,variants,predict
from ticformer.c2_align import extract
from ticformer.c2_packet import make_windows
from ticformer.c2_moments import local


def aggregates(file,n):
    if file is None:
        return None
    with np.load(file,allow_pickle=False) as z:
        v=z["values"]
        if len(v)!=n or not np.isfinite(v).all():
            raise ValueError("Unaligned capture")
        return dict(zip(z["columns"],make_windows(v[10:].astype(float)).transpose(2,0,1)))


def inputs(csv,capture=None,extra=None):
    if (capture is None)!=(extra is None):
        raise ValueError("Provide both matching aggregate files or neither")
    data=pd.read_csv(csv,usecols=BASE24_FEATURES)[BASE24_FEATURES].to_numpy(float)
    if len(data)<20:
        raise ValueError("At least 20 input rows required")
    raw=make_windows(data[10:])
    x=features(extract(raw,aggregates(capture,len(data))),capture is None)
    x.update(local(raw,aggregates(extra,len(data))))
    return x


def predict_run(csv,model,capture=None,extra=None,variant=None):
    mode="kpi" if capture is None else "extended"
    tag=variant or ("type_only" if mode=="kpi" else "power_type_only")
    if tag not in plans(False)[mode] and tag not in variants(mode):
        raise ValueError("Variant unavailable for this input mode")
    x=inputs(csv,capture,extra)
    n=len(x["target"])
    _,gap,votes=next(predict(x,model,mode,[n],[tag]))
    kind=votes.argmax(1)+1
    return pd.DataFrame(dict(end_index=np.arange(n)+19,variant=tag,alarm_margin=gap,
        alarm=gap>=0,type_if_alarm=kind,prediction=np.where(gap>=0,kind,0)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--capture",type=Path)
    p.add_argument("--extra",type=Path)
    p.add_argument("--variant")
    a=p.parse_args()
    predict_run(a.csv,a.model,a.capture,a.extra,a.variant).to_csv(a.out,index=False,mode="x")
