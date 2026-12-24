"""C2 V11. Local, offset-invariant views and conditional load alignment."""
import numpy as np
from ticformer.c2_packet import window_views


def summarize(x,mask=None):
    # Population moments and roughness within one ten-bin window.
    m=np.ones_like(x,bool) if mask is None else mask
    count=m.sum(1).clip(1)
    mu=(x*m).sum(1)/count
    diff=(x-mu[:,None])*m
    sd=np.sqrt((diff**2).sum(1)/count)
    valid=m[:,1:]&m[:,:-1]
    mad=(np.abs(np.diff(x,axis=1))*valid).sum(1)/valid.sum(1).clip(1)
    return np.column_stack([mu,sd,mad])


def local(kpi,c=None):
    if kpi.shape[1:]!=(10,24) or not np.isfinite(kpi).all():
        raise ValueError("Expected finite windows")
    def join(*args):
        a=np.column_stack(args).astype("float32")
        if not np.isfinite(a).all():
            raise ValueError("Invalid local statistics")
        return a
    def stats(*values):
        return join(*(summarize(v) for v in values))
    x=kpi.transpose(2,0,1)
    n,total=x[15],x[18].clip(1)
    ok=n>0
    # Center each RSSI series locally, never on a target batch or trace.
    power=join(summarize(x[1],ok)[:,1:],summarize(x[5])[:,1:],
               summarize(x[1]-x[5],ok),summarize(x[2],n>1),
               stats(x[6],x[2]/(1+x[6])),summarize((x[1]-x[5])/(1+x[6]),ok))
    service=stats(n/total,x[3]*n,x[4]*n,x[20]/(n+1),x[20]*n,
                  x[13]/(1+np.abs(x[16])),x[14]/(1+x[17]),x[23],
                  x[9],x[11],x[8]/(1+np.abs(x[7])),x[4]/(.0001+x[3]))
    # Local co-fluctuations, with no absolute timestamp, device ID or load field.
    z=np.stack([np.log1p(n),np.log(total),x[3]*n,x[4]*n,x[7],x[8],
                x[9],x[11],x[13],x[16],x[20],x[23]],axis=2)
    z=(z-z.mean(1,keepdims=True))/(z.std(1,keepdims=True)+1e-5)
    co=np.einsum("nti,ntj->nij",z,z)/10
    u,v=np.triu_indices(z.shape[2],1)
    result={"power":power,"service":service,"coupling":join(co[:,u,v])}
    if c is None:
        return result
    valid=c["coverage"]*total
    def relative(a,b,ma,mb):
        return summarize(a-b,ma&mb)
    offsets=[]
    for k in ("ack","cts","blockack","qos","data","beacon","management"):
        has=c[k+"_n"]>0
        val=c[k+"_rssi"]
        offsets.extend([relative(val,c["valid_rssi"],has,valid>0),
                        relative(val,x[1],has,ok),summarize(c[k+"_sd"],has)])
    for k,l in [("ctrl","tx"),("bad","good"),("legacy","ht"),("bad","tx")]:
        offsets.append(relative(c[k+"_dbm"],c[l+"_dbm"],c[k+"_valid"]>0,c[l+"_valid"]>0))
    result["offsets"]=join(*offsets)
    rates=[]
    for a,b in [("legacy_error","legacy_total"),("ht_error","ht_total"),
                ("data_retry_count","data_total"),("no_signal_error","no_signal_total"),
                ("qos","data_total"),("rts","cts"),("ba","qos"),
                ("ack_n","blockack_n"),("legacy_data","data_total"),("short_ctrl","long_ctrl")]:
        num,den=c[a],c[b]
        rates.extend([summarize(num/den.clip(1),den>0),
                      num.sum(1)/den.sum(1).clip(1)])
    for k in ("ack","blockack","qos","data","beacon","management","cts"):
        rates.extend([summarize(c[k+"_n"]/valid.clip(1)),summarize(c[k+"_retry"],c[k+"_n"]>0)])
    result["shares"]=join(*rates)
    # Entropy, shape and normalized changes are insensitive to total frame count.
    shape=[]
    for key,bins in [("gap_rx",10),("gap_error",10),("gap_success",10),
                     ("mcs_large",8),("mcs_retry",8),("mcs_bad",8),
                     ("change_response",8),("change_idle",8),("rate_ctrl",10),("rate_bad",10)]:
        h=np.stack([c[f"phy_{key}_{i}"] for i in range(bins)],axis=2)
        count=h.sum(2)
        p=h/count[:,:,None].clip(1)
        mu=p@np.arange(bins)
        var=(p@np.arange(bins)**2-mu**2).clip(0)
        entropy=-(p*np.log(p.clip(1e-10))).sum(2)
        shape.extend(summarize(val,count>0) for val in (mu,var,entropy))
    result["shape"]=join(*shape)
    return result


def extract(kpi,c=None):
    return {**window_views(kpi,c),**local(kpi,c)}


def fit(x,y,d,seed,align,prototypes=False):
    if not np.isfinite(x).all() or not np.isin(y,range(7)).all():
        raise ValueError("Invalid training data")
    loads=np.unique(d)
    if len(loads)<2 or len(np.unique(d*7+y))!=7*len(loads):
        raise ValueError("Incomplete class/domain grid")
    a=np.arcsinh(x.astype(float))
    mu,scale=a.mean(0),a.std(0).clip(.001)
    z=np.tanh(.7*(a-mu)/scale)
    centers=np.array([[z[(y==i)&(d==j)].mean(0) for j in loads] for i in range(7)])
    noise=centers-centers.mean(1,keepdims=True)
    projection=np.eye(z.shape[1])
    if align:
        # Low-rank inverse square-root of within-class source-mean drift.
        drift=noise.reshape(-1,z.shape[1])
        _,s,basis=np.linalg.svd(drift/np.sqrt(len(drift)),full_matrices=False)
        projection-=(basis.T*(1-1/np.sqrt(1+100*s*s)))@basis
    p=dict(mu=mu,scale=scale,projection=projection)
    rng=np.random.default_rng(seed)
    p["freq"]=rng.normal(size=(z.shape[1],64))*1.8/np.sqrt(z.shape[1])
    h=design(x,p)
    means=np.array([[h[(y==i)&(d==j)].mean(0) for j in loads] for i in range(7)])
    cells=7*d+y
    weight=1/np.bincount(cells)[cells]
    weight/=weight.sum()
    for name,classes in [("det",np.arange(7)),("type",np.arange(1,7))]:
        center=means[classes].mean(1)
        off=means[classes]-center[:,None,:]
        residual=h-means[y,np.searchsorted(loads,d)]
        w=weight*np.isin(y,classes)
        cov=(residual.T*w)@residual/w.sum()
        drift=off.reshape(-1,h.shape[1])
        cov+=4*drift.T@drift/len(drift)+.14*np.eye(h.shape[1])
        coef=np.linalg.solve(cov,(center-center.mean(0)).T)
        temp=max(.05,np.diag((center-center.mean(0))@coef).mean()*.32)
        p[name+"_w"]=coef/temp
        p[name+"_b"]=-.5*((center+center.mean(0))*coef.T).sum(1)/temp
        if prototypes and name=="det":
            # Keep a separate normal and six interference centers for each source.
            centers=means.transpose(1,0,2).reshape(-1,h.shape[1])
            coef=np.linalg.solve(cov,(centers-center.mean(0)).T)
            p["proto_w"]=coef/temp
            p["proto_b"]=-.5*((centers+center.mean(0))*coef.T).sum(1)/temp
    return p


def design(x,p):
    z=np.tanh(.7*(np.arcsinh(x.astype(float))-p["mu"])/p["scale"])@p["projection"]
    phase=z@p["freq"]
    return np.column_stack([z,np.sin(phase),np.cos(phase)])


def score(x,p):
    h=design(x,p)
    det=h@p["det_w"]+p["det_b"]
    typ=h@p["type_w"]+p["type_b"]
    # Pack the clean logit so strongest type vs clean has the detector margin.
    clean=typ.max(1)-(det[:,1:].max(1)-det[:,0])
    return np.column_stack([clean,typ])
