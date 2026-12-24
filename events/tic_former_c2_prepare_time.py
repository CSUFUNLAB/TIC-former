"""C2 matched control: keep three source domains in both halves of cross-fitting."""
from pathlib import Path
import json

import numpy as np
from c2_baseline_features import sequence
from tic_former_c1_c2_prepare import LOADS, KEYS, fit, features, read_all


def half_indices(lengths, first):
    """Fit/transform on opposite halves. Omit 9 fit windows next to the boundary."""
    tr, va, sizes = [],[],[]
    offset = 0
    for size in lengths:
        mid = size//2
        if mid<=9:
            raise ValueError("Too short to separate raw records")
        idx = np.arange(offset,offset+size)
        tr.append(idx[mid+9:] if first else idx[:mid-9])
        va.append(idx[:mid] if first else idx[mid:])
        sizes.append(len(va[-1]))
        offset += size
    return np.concatenate(tr),np.concatenate(va),sizes


def project(data,y,d,train,valid,state_path):
    rows = train[::3]
    state_path.mkdir(parents=True)
    models = {}
    for i,k in enumerate(KEYS):
        models[k]=fit(data[k][rows],y[rows],d[rows],700+i,False)
        np.savez_compressed(state_path/(k+".npz"),**models[k])
    return features({k:v[valid] for k,v in data.items()},models)


def main():
    root=Path("local_data")
    original=root/"v21"/"C2"
    dest=root/"v21_time"/"C2"
    dest.mkdir(parents=True,exist_ok=False)
    for held,fold in enumerate(LOADS):
        folder=dest/fold
        folder.mkdir()
        sources=[k for k in LOADS if k!=fold]
        x,y,d,n=read_all(root,"C2","train",sources)
        if set(d)!=set(range(4))-{held}:
            raise ValueError("Unexpected source set")
        result=np.full((len(y),10,36),np.nan,dtype=np.float32)
        for first in [True,False]:
            tr,va,sizes=half_indices(n,first)
            raw=project(x,y,d,tr,va,folder/("first" if first else "second"))
            result[va]=sequence(raw,sizes)
        if not np.isfinite(result).all():
            raise ValueError("Incomplete features")
        with np.load(original/fold/"train.npz") as src:
            for k,v in (("y",y),("d",d),("lengths",n)):
                np.testing.assert_array_equal(src[k],v)
        np.savez(folder/"train.npz",x=result,y=y,d=d,lengths=n)
        # Preserve even the validation features, isolating changes to training inputs.
        from shutil import copyfile
        for part in ("val","test"):
            copyfile(original/fold/(part+".npz"),folder/(part+".npz"))
        meta=json.loads((original/fold/"metadata.json").read_text())
        meta["partitions"]["train"]=dict(count=len(y),plan="two-half temporal cross-fit",
                                         gap_windows=9,reset_at_midpoint=True)
        (folder/"metadata.json").write_text(json.dumps(meta,indent=2))
        print(fold,len(y),flush=True)


if __name__=="__main__":
    main()
