"""Local timing and radio statistics derived from the ten original bins."""
import numpy as np

from ticformer.exposure import counts

MODES = ("timing","radio","combined","support")


def fit_radio(train,mean,scale,mode):
    if mode not in ("radio","support"):
        raise ValueError("Unknown signal recipe")
    reference = reference_rate(train,mean,scale)
    changed = local_evidence(train,mean,scale,mode,reference)
    block = changed[:,:,29:32].reshape(-1,3).astype(float)
    return reference,block.mean(0),block.std(0)


def transform_radio(x,mean,scale,mode,fit):
    reference,center,spread = fit
    changed = local_evidence(x,mean,scale,mode,reference)
    delta = changed[:,:,29:32]-center
    changed[:,:,29:32] = np.divide(delta,spread,out=np.zeros_like(delta),where=spread>1e-10)
    return changed


def effective_signal(level,spread,total):
    """Moment proxies, not estimates of individual frame RSSIs or exact coverage."""
    # A missing RSSI is encoded as -110 dBm by the frame extractor.
    delta = level+110.
    first = total*delta
    second = first*delta+np.maximum(total-1.,0.)*spread**2
    usable = (first>1e-3) & (second>1e-6)
    count = np.divide(first**2,second,out=np.zeros_like(second),where=usable)
    size = np.divide(second,first,out=np.zeros_like(second),where=usable)
    return count,size


def residual_signal(n,g,a,s,b,u):
    """Proxy support and offset above -110 dBm for non-target frames."""
    first = g*(b+110)-n*(a+110)
    second = (g*(b+110)**2 + np.maximum(g-1,0)*u**2
              - n*(a+110)**2 - np.maximum(n-1,0)*s**2)
    use = (g>n) & (first>1e-3) & (second>1e-6)
    ratio = np.divide(second,first,where=use,out=np.zeros_like(first,dtype=float))
    # Smaller root of S2 = S1^2/k + (k-1)*variance. Bound the dispersion
    # below half of S2/S1 to avoid an unstable double root for weak signals.
    var = np.minimum(15.**2,(.4*ratio)**2)
    base = second+var
    denom = base+np.sqrt(np.maximum(0.,base**2-4*var*first**2))
    support = np.divide(2*first**2,denom,where=use,out=np.zeros_like(ratio))
    support = np.minimum(support,g-n)
    level = np.divide(first,support,where=support>0,out=np.zeros_like(ratio))
    return support,level


def reference_rate(train,mean,scale):
    n,_ = counts(train,mean,scale)
    if not (n>0).any():
        raise ValueError("No target transmissions in training")
    return float(np.median(train[:,:,7][n>0].astype(float))*scale[7]+mean[7])


def local_evidence(x,mean,scale,mode,reference=None):
    n,g = counts(x,mean,scale)
    if mode not in MODES+("residual",) or not np.allclose(x[:,:,29:34],x[:,:,[2,6,8,14,17]],
                                            atol=1e-5,rtol=1e-5):
        raise ValueError("Expected standardized duplicated range proxies and a known mode")
    out = x.copy()

    def raw(i):
        return x[:,:,i].astype(float)*scale[i]+mean[i]

    if mode in ("timing","combined"):
        # Express integrated clock error in units of local average packet spacing.
        mu = raw(3).clip(min=0)
        sd = raw(4).clip(min=0)
        drift = np.cumsum(n*mu-.2,axis=1)
        drift -= drift.mean(1,keepdims=True)
        out[:,:,32] = drift*n.sum(1,keepdims=True)/2.
        within = (n-1).clip(min=0)*sd**2
        out[:,:,33] = within/np.maximum(within+n*mu**2,1e-12)
    if mode in ("radio","combined","support","residual"):
        if reference is None or not np.isfinite(reference):
            raise ValueError("Missing training rate anchor")
        for col,total,dest in ((1,n,29),(5,g,30)):
            level = raw(col)
            if mode=="residual" and col==5:
                k,signal = residual_signal(n,g,raw(1),raw(2),level,raw(6))
                center = (k*signal).sum(1,keepdims=True)/k.sum(1,keepdims=True).clip(min=1)
                out[:,:,dest] = np.sqrt(k)*np.abs(signal-center)/15.
                continue
            if mode=="support" and col==5:
                total,level = effective_signal(level,raw(6),total)
            center = (total*level).sum(1,keepdims=True)/total.sum(1,keepdims=True).clip(min=1)
            variance = (np.maximum(total-1,0)*raw(col+1)**2).sum(1,keepdims=True)
            df = np.maximum(total-1,0).sum(1,keepdims=True)
            spread = np.sqrt(variance/df.clip(min=1)+.5**2)
            deviation = np.where(total>0,np.abs(level-center)/spread,0.)
            out[:,:,dest] = deviation*np.sqrt(total) if mode=="support" else deviation
        # Fraction of off-anchor frames for a two-rate bin, a moment ratio otherwise.
        delta = raw(7)-reference
        signal = n*delta**2
        energy = signal+(n-1).clip(min=0)*raw(8)**2
        out[:,:,31] = np.divide(signal,energy,where=energy>1e-6,out=np.zeros_like(signal))
        if mode=="support":
            out[:,:,31] *= n
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite window evidence")
    return out
