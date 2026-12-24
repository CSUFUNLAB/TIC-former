"""Causal frame count and consensus features for exploratory C2 V17."""
import numpy as np
from scipy.special import expit, softmax

GROUPS = {"interval": ("clock_",),
          "response": ("clock_reply_", "clock_post_", "clock_bad_", "clock_retry_"),
          "length": ("dist_size_",),
          "relative_power": ("dual_",),
          "errors": ("phy_rate_bad_","dist_size_lost_","clock_bad_","phy_gap_error_","dual_bad_")}


def counts(files):
    out = {}
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            data = z["values"]
            if len(data)<20 or data.ndim!=2 or len(z["columns"])!=data.shape[1]:
                raise ValueError("Bad capture")
            for j,name in enumerate(z["columns"]):
                if not any(name.startswith(keys) for keys in GROUPS.values()):
                    continue
                if name in out or (data[:,j]<0).any() or not np.isfinite(data[:,j]).all():
                    raise ValueError("Invalid event column")
                out[name] = data[10:,j]
    result = {}
    expected = [112,56,95,60,63]
    for (name,keys),width in zip(GROUPS.items(),expected):
        x = np.column_stack([out[k] for k in sorted(out) if k.startswith(keys)])
        if x.shape[1]!=width:
            raise ValueError(f"Unexpected {name} width {x.shape[1]}")
        s = np.cumsum(x,0,dtype=float)
        s[10:] -= s[:-10].copy()
        result[name] = (s[9:]/10).astype(np.float32)
    return result


def gates(arr, keys):
    def margin(name):
        return arr[:,keys.index(name),0]
    time, rate, tails = map(margin,("timing","rate","tails"))
    # Conservative combination: low timing or weak signal evidence can veto an alarm.
    joint = np.minimum(time, tails)
    return {"joint": expit(joint), "blend": .65*expit(joint)+.35*expit(rate),
            "time_rate": .65*expit(time)+.35*expit(rate)}


def types(t,extra):
    scores = softmax(extra[:,:,1:],axis=2)
    clock,response,size,level,errors = scores.transpose(1,0,2)
    return {"base":t, "events":.55*t+.45*scores.mean(1),
            "interval":.55*t+.30*clock+.15*size,
            "reply":.60*t+.20*response+.20*level}
