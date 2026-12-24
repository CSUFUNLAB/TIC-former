"""V15 local moment ratios and optional relative frame statistics."""
import numpy as np
from ticformer.c2_align import summarize

KPI=("moment","events")
POWER=("dual_a","dual_b","swing")
CLOCK=("clock_a","clock_b","clock_c")


def moment_ratio(mean,sd,n):
    # If X=RSSI+110 is zero for missing samples, E[X^2]/E[X]
    # cancels the missing fraction. This is a size-biased level proxy,
    # not the conditional mean RSSI. E[X]^2/E[X^2] is a support proxy.
    m=np.maximum(mean+110.,0)
    second=m*m+sd**2*(n-1).clip(0)/n.clip(1)
    return (np.divide(second,m,out=np.zeros_like(m),where=m>1e-6),
            np.divide(m*m,second,out=np.zeros_like(m),where=second>1e-6))


def local(x,c=None):
    if x.shape[1:]!=(10,24) or not np.isfinite(x).all():
        raise ValueError("Expected finite 10-bin KPI windows")
    def stack(*args):
        return np.column_stack(args).astype(np.float32)
    def robust(a):
        q=np.quantile(a,[.1,.5,.9],axis=1)
        return stack(summarize(a),q[1],q[2]-q[0])
    z=x.transpose(2,0,1)
    n=z[18]
    level,support=moment_ratio(z[5],z[6],n)
    target=z[15]
    valid=target>0
    count=n*support
    contrast=z[1]+110.-level
    m=stack(robust(level),robust(support),summarize(contrast,valid),
            summarize(contrast/level.clip(1),valid),robust(target/count.clip(1)),
            robust((z[9]*n)/count.clip(1)),robust(z[16]*n/count.clip(1)))
    # Normalize event and service counts to distinguish rarity from load.
    e=stack(robust(z[9]*n),robust(z[11]*target),robust(target/z[22].clip(1)),
            robust((z[20]+1e-4)/(z[3]*1000+.1)),robust(z[7]/(1+z[8])),
            robust(z[13]/(1+z[14])),robust(z[17]/(z[16]+1)),
            robust(z[4]*target),robust(z[19]/(z[20]+.01)),
            robust((z[9]>0).astype(float)),robust((z[13]>0).astype(float)))
    out=dict(moment=m,events=e)
    if c is not None:
        groups={"dual_a":("dual",10,["data","ctrl","beacon"]),
                "dual_b":("dual",10,["ht","bad","retry"]),
                "swing":("swing",8,["fast","slow"]),
                "clock_a":("clock",14,["all","miss"]),
                "clock_b":("clock",14,["bad","post","retry"]),
                "clock_c":("clock",14,["ctrl","data","reply"])}
        for k,(prefix,width,keys) in groups.items():
            parts=[]
            for name in keys:
                hist=np.stack([c[f"{prefix}_{name}_{i}"] for i in range(width)],axis=-1)
                if hist.shape[:2]!=n.shape or (hist<0).any() or not np.isfinite(hist).all():
                    raise ValueError("Bad histogram")
                total=hist.sum(1)
                probs=total/total.sum(1,keepdims=True).clip(1)
                per=hist/hist.sum(2,keepdims=True).clip(1)
                parts.extend([np.sqrt(probs),np.sqrt(per).std(1)])
            out[k]=stack(*parts)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Non-finite view")
    return out
