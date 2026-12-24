"""One ordered trace, no labels. Give matching capture9, capture15 and capture16 NPZs."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from c2_fusion import MODES, LOADS, infer, aggregate, configs, score_bank, event_scores
from infer_c2_moments import inputs, aggregates
from ticformer.c2_profile import frame_views
from ticformer.c2_events import counts


def predict_run(csv,capture,extra,profile,root,fold,seeds=(42,43,44),mode="rare",method="ensemble",
                v22=None, hold=False):
    if hold and v22 is None:
        raise ValueError("--hold requires --v22")
    if fold not in LOADS or not seeds or len(set(seeds))!=len(seeds) or mode not in MODES:
        raise ValueError("Invalid fold, seed list or mode")
    if len({Path(p).name for p in (capture,extra,profile)})!=1:
        raise ValueError("Use matched capture files with the same basename")
    x = inputs(csv,capture,extra)
    n = len(x["target"])
    x.update(frame_views((n,10),aggregates(profile,n+19)))
    events = counts([capture,extra,profile])
    paths = SimpleNamespace(base=root/"moment_models",runs=root/"event_models",
                            consensus=root/"consensus_models")
    pairs = []
    for seed in seeds:
        sub = Path(str(seed))/fold
        params = configs(paths,sub)
        raw = score_bank(x,paths.base/sub,root/"profile_models"/sub)
        e = event_scores(events,paths.runs/sub)
        pairs.append(infer(raw,e,[n],*params,mode)["fusion"])
    gap,t = aggregate(pairs,method)
    kind = t.argmax(1)+1
    alarm = gap>=0
    if v22 is not None:
        import json
        from tic_former_c2_gate import combined, SEEDS
        if tuple(seeds)!=SEEDS or mode!="rare" or method!="ensemble":
            raise ValueError("V22 requires V17 rare ensemble with seeds 42,43,44")
        cfg = json.loads((Path(v22)/(fold+".json")).read_text())
        if cfg["domains"] != [d for d in LOADS if d!=fold]:
            raise ValueError("Incompatible V22 calibration")
        alarm = combined(np.stack([g for g,_ in pairs]), [n], cfg["scale"], hold)
    return pd.DataFrame(dict(end_index=np.arange(n)+19,alarm_margin=gap,
        alarm=alarm,type_if_alarm=kind,prediction=np.where(alarm,kind,0)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["csv","capture","extra","profile","out"]:
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--fold",choices=LOADS,required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--mode",choices=MODES,default="rare")
    p.add_argument("--method",choices=["ensemble","median","log_pool"],default="ensemble")
    p.add_argument("--v22",type=Path,help="V22 calibration directory; alarm_margin remains the V17 score")
    p.add_argument("--hold",action="store_true",help="Require 3 negatives before clearing a V22 alarm")
    a = p.parse_args()
    predict_run(a.csv,a.capture,a.extra,a.profile,a.root,a.fold,a.seeds,a.mode,a.method,a.v22,a.hold).to_csv(
        a.out,index=False,mode="x")
