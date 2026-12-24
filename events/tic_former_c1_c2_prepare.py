"""V21 exploratory C1/C2: chronological event evidence and leave-source-out stacking."""
import argparse
import json
from pathlib import Path

import numpy as np
from c2_packet import LOADS, load
from c2_baseline_features import sequence
from ticformer.c2_align import fit, score

VIEWS = {"c2_v11": ("timing","rate","frame_mix","service"),
         "c2_v15": ("dual_a","dual_b","swing"),
         "c2_v16": ("tails","retry_sizes","transitions"),
         "c2_v17": ("interval","response","length","relative_power","errors")}
KEYS = sum(VIEWS.values(),())
VOTES = (("frame_mix","service"),("dual_a","dual_b","swing"),
         ("retry_sizes","transitions","tails"),("interval","length"),
         ("response","relative_power","errors"))


def cut(n, protocol, part):
    # n windows represent n+9 original records; no shared rows at a time boundary.
    stop = int(.8*(n+9))
    if protocol=="C2":
        return {"train":slice(0,stop-9),"val":slice(stop,None),"test":slice(None)}[part]
    start = int(.8*stop)
    return {"train":slice(0,start-9),"val":slice(start,stop-9),"test":slice(stop,None)}[part]


def read_all(root, protocol, part, domains):
    data = {}
    ref = None
    for version,keys in VIEWS.items():
        sizes = []
        # In the event caches "test" means the complete unsplit recording.
        x,y,d = load(root/version,domains,"test",keys,sizes)
        if ref is not None:
            for a,b in zip((y,d,sizes),ref):
                np.testing.assert_array_equal(a,b)
        ref = y,d,sizes
        data.update(x)
    chunks = []
    offset = 0
    for length in sizes:
        chunks.append(np.arange(offset,offset+length)[cut(length,protocol,part)])
        offset += length
    idx = np.concatenate(chunks)
    return {k:data[k][idx] for k in KEYS},y[idx],d[idx],list(map(len,chunks))


def features(x,states):
    raw = {k:score(x[k],p) for k,p in states.items()}
    margins = {k:v[:,1:].max(1)-v[:,0] for k,v in raw.items()}
    gate = np.column_stack([margins[k] for k in ("timing","rate","tails","interval","errors")]+
                           [np.minimum(margins["timing"],margins["tails"])])
    blocks = [gate]
    for group in VOTES:
        s = np.mean([raw[k][:,1:] for k in group],axis=0)
        blocks.append(s-s.mean(1,keepdims=True))
    return np.column_stack(blocks).clip(-12,12).astype(np.float32)


def fold_plan(protocol, part, domains):
    if protocol=="C2" and part!="test":
        return [(tuple(i for i in domains if i!=j),j) for j in domains]
    return [(tuple(domains),None)]


def prepare(a):
    dest = a.out/a.protocol
    dest.mkdir(parents=True,exist_ok=False)
    train = {}
    def get_train(domain):
        if domain not in train:
            train[domain] = read_all(a.root,a.protocol,"train",[domain])
        return train[domain]
    def fit_sources(ids):
        samples = [get_train(LOADS[i]) for i in ids]
        y,d = [np.concatenate([s[i] for s in samples]) for i in (1,2)]
        if set(d)!=set(ids):
            raise ValueError("Unexpected training domains")
        # Subsample the overlapping windows, keeping every class in each domain.
        rows = np.arange(0,len(y),3)
        result = {}
        folder = dest/"models"/"".join(map(str,ids))
        folder.mkdir(parents=True)
        for i,k in enumerate(KEYS):
            x = np.concatenate([s[0][k] for s in samples])[rows]
            result[k] = fit(x,y[rows],d[rows],700+i,False)
            np.savez_compressed(folder/(k+".npz"),**result[k])
        return result
    models = {}
    for held in ([None] if a.protocol=="C1" else range(4)):
        domains = [i for i in range(4) if i!=held]
        fold = "all" if held is None else LOADS[held]
        path = dest/fold
        path.mkdir()
        meta = dict(held=fold,sources=[LOADS[i] for i in domains],recipe="events-v21",
                    views=VIEWS,votes=VOTES,partitions={})
        for part in ("train","val","test"):
            names = [fold] if held is not None and part=="test" else meta["sources"]
            x,y,d,n = read_all(a.root,a.protocol,part,names)
            ref = a.root/a.protocol
            if held is not None:
                ref = ref/("fold_"+fold)
            for key,arr in (("y",y),("y_bg",d)):
                np.testing.assert_array_equal(arr,np.load(ref/(part+"_data")/(part+"_"+key+".npy")))
            out = np.full((len(y),36),np.nan,np.float32)
            plan = fold_plan(a.protocol,part,domains)
            for ids,j in plan:
                if held in ids or j in ids:
                    raise ValueError("Invalid source assignment")
                if ids not in models:
                    models[ids]=fit_sources(ids)
                mask = np.ones(len(y),bool) if j is None else d==j
                out[mask]=features({k:v[mask] for k,v in x.items()},models[ids])
            if not np.isfinite(out).all():
                raise ValueError("Nonfinite evidence")
            seq = sequence(out,n)
            np.savez(path/(part+".npz"),x=seq,y=y,d=d,lengths=n)
            meta["partitions"][part]=dict(count=len(y),plan=plan)
            print(a.protocol,fold,part,len(y),flush=True)
        (path/"metadata.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol",choices=("C1","C2"))
    p.add_argument("--root",type=Path,default=Path("local_data"))
    p.add_argument("--out",type=Path,default=Path("local_data/v21"))
    prepare(p.parse_args())
