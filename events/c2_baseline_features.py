"""C2 enhanced baseline input. Fit supervised Fisher coordinates on sources only."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import helmert
from c2_packet import LOADS, load
from ticformer.c2_stable import trailing

# Six sources of evidence, six Fisher contrasts per group. No TIC predictions.
GROUPS = (("timing","rate","retry_sizes","transitions"),
          ("dual_a","dual_b","swing"), ("frame_mix","offsets","tails"),
          ("interval","response"), ("length","errors","relative_power"),
          ("radio_diff","ctrl_diff","shape","service"))
FILES = {"c2_v11":("timing","rate","frame_mix","offsets","shape","service"),
         "c2_v15":("dual_a","dual_b","swing"),
         "c2_v16":("retry_sizes","transitions","tails","radio_diff","ctrl_diff"),
         "c2_v17":("interval","response","length","errors","relative_power")}


def read(root,domains,part):
    x = {}
    ref = None
    for folder,keys in FILES.items():
        n = []
        data,y,d = load(root/folder,domains,part,keys,n)
        if ref is not None:
            for a,b in zip(ref,(y,d,n)):
                np.testing.assert_array_equal(a,b)
        ref = y,d,n
        x.update(data)
    return x,y,d,n


def fit(x,y,d,*,n_sources=3):
    loads = np.unique(d)
    if (n_sources not in (2,3) or len(loads)!=n_sources or set(y)!=set(range(7))
            or len(np.unique(7*d+y))!=7*n_sources):
        raise ValueError("Incomplete source loads")
    z = np.arcsinh(x.astype(float))
    mu,sd = z.mean(0),z.std(0).clip(.001)
    z = np.tanh(.7*(z-mu)/sd)
    centers = np.array([[z[(d==j)&(y==i)].mean(0) for j in loads] for i in range(7)])
    drift = (centers-centers.mean(1,keepdims=True)).reshape(-1,z.shape[1])
    within = z-centers[y,np.searchsorted(loads,d)]
    cov = within.T@within/len(z)+4*drift.T@drift/len(drift)+.14*np.eye(z.shape[1])
    axes = np.linalg.solve(cov,centers.mean(1).T@helmert(7).T)
    scale = (z@axes).std(0).clip(.001)
    return dict(mu=mu,sd=sd,axes=axes/scale,center=z.mean(0))


def project(x,p):
    z = np.tanh(.7*(np.arcsinh(x.astype(float))-p["mu"])/p["sd"])
    return ((z-p["center"])@p["axes"]).astype("float32")


def sequence(z,n):
    # Ten successive means of 15 trailing 200 ms strides: max span 31.8 s.
    # Only left padding, never share history across recording boundaries.
    m = trailing(z,n,15)
    chunks = []
    start = 0
    for length in n:
        idx = np.arange(length)[:,None]-15*np.arange(9,-1,-1)
        chunks.append(m[start+idx.clip(0)])
        start += length
    return np.concatenate(chunks)


def prepare(root,out,fold):
    held = LOADS.index(fold)
    sources = [d for d in LOADS if d!=fold]
    dest = out/fold
    dest.mkdir(parents=True,exist_ok=False)
    states = []
    for part in ("train","val","test"):
        x,y,d,n = read(root,[fold] if part=="test" else sources,part)
        if set(d)!=({held} if part=="test" else set(range(4))-{held}):
            raise ValueError("Wrong domains")
        blocks = []
        for i,keys in enumerate(GROUPS):
            raw = np.column_stack([x[k] for k in keys])
            if not np.isfinite(raw).all():
                raise ValueError("Invalid feature")
            if part=="train":
                states.append(fit(raw,y,d))
                np.savez_compressed(dest/f"projection_{i}.npz",**states[-1])
            blocks.append(project(raw,states[i]))
        data = sequence(np.column_stack(blocks),n)
        if not np.isfinite(data).all():
            raise ValueError("Invalid projection")
        np.savez(dest/(part+".npz"),x=data,y=y,d=d,lengths=n)
        print(fold,part,data.shape,flush=True)
    (dest/"metadata.json").write_text(json.dumps(dict(held=fold,sources=sources,groups=GROUPS,
        views=FILES,steps=10,strides_per_step=15,supervised_source_only=True),indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("local_data"))
    p.add_argument("--out",type=Path,default=Path("local_data/c2_baselines_v18"))
    a = p.parse_args()
    for f in LOADS:
        prepare(a.root,a.out,f)
