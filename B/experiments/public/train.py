"""Compact JamShield training. No archived scores or weights are inputs."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"common"))
from model.TIC_Former import TIC_Former
from ticformer.comparisons import Adapter
from utils.losses import minimax_kl_loss
from report import score
from archived import matrix

FOLDS = {"A": ("all",), "B1": ("10db", "20db", "25db", "additional_end_devices",
           "dynamic_gain", "los", "nlos"), "B2": ("constant", "random", "reactive")}
NAMES = {"tic":"TIC-Former", "dlinear":"DLinear", "timesnet":"TimesNet",
         "itransformer":"iTransformer", "timemixer":"TimeMixer", "seed":"SEED-TSC",
         "softshape":"SoftShape", "aptf":"APTF", "aptf_cdann":"APTF + CDANN",
         "jamshield":"JamShield (offline adaptation)"}
SEEDS = (42, 43, 44)


def save(file, obj):
    with file.open("x", encoding="utf-8") as fp:
        json.dump(obj, fp, indent=2, allow_nan=False)


def split(folder, part):
    def read(k):
        return np.load(folder/(part+"_data")/(part+"_"+k+".npy"), allow_pickle=False)
    x, y = read("X"), read("y")
    if x.shape != (len(y),10,37) or set(y) != {0,1} or not np.isfinite(x).all():
        raise ValueError(f"Bad {part} data: {folder}")
    return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)


@torch.inference_mode()
def predict(net, x):
    net.eval()
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(1701))
    prob = torch.empty(len(x))
    for ix in order.split(256):
        prob[ix] = net(x[ix])["logits"].softmax(-1)[:,1]
    if not torch.isfinite(prob).all():
        raise ValueError("Nonfinite predictions")
    return prob.numpy()


def domains(folder, protocol, fold, y):
    meta = np.load(folder/"train_data/train_z.npy", allow_pickle=False)
    values = meta[:,3 if protocol=="B1" else 2].astype(str)
    names, ids = np.unique(values, return_inverse=True)
    if fold in names or len(names)<3 or not np.array_equal(values=="benign", y.numpy()==0):
        raise ValueError("Unexpected training domain metadata")
    return torch.LongTensor(ids), names.tolist()


def fit(folder, out, protocol, fold, method):
    x, y = split(folder, "train")
    xv, yv = split(folder, "val")
    d, names = torch.zeros_like(y), ["none"]
    if method == "aptf_cdann":
        d, names = domains(folder, protocol, fold, y)
    if method == "tic":
        net = TIC_Former(win_size=10, enc_in=37, c_out=2, num_bg_classes=1,
                         d_model=32, n_heads=4, e_layers=1, d_ff=96, dropout=.1,
                         patch_len=8, stride=4, phy_len=37, mac_len=0, app_len=0,
                         use_var_domain=True, use_csa=False, use_gated_fusion=True, lambda_gate=.001)
        net.set_grl(False, 0)
    else:
        net = Adapter(method,37,classes=2,domains=len(names))
    optim = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim,12,eta_min=.0002)
    history, losses, best = [], [], -1
    def validate():
        return score(matrix(yv.numpy(), predict(net,xv)>=.5, 2), protocol!="B2")
    for epoch in range(12):
        net.train()
        if method=="softshape":
            net.epoch = epoch
        total = 0.
        for ix in torch.randperm(len(y)).split(256):
            optim.zero_grad(set_to_none=True)
            result = net(x[ix])
            ce = F.cross_entropy(result["logits"], y[ix], reduction="none")
            if method=="tic":
                loss = ce.mean()+result["loss_gate"]
                if epoch>10 and len(result["prior"]):
                    kl = [minimax_kl_loss(p,s.detach()).mean()
                          for p,s in zip(result["prior"],result["series"])]
                    loss = loss+.2*(epoch-10)/2*torch.stack(kl).mean()
            else:
                loss = net.objective(result,ce,d[ix],y[ix])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            total += loss.item()*len(ix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            optim.step()
        schedule.step()
        losses.append(total/len(y))
        history.append(validate())
        if best < 0 or history[-1] > history[best]:
            best = epoch
            torch.save(net.state_dict(),out/"best.pth")
        elif epoch-best >= 4:
            break
    save(out/"selection.json",dict(epoch=best+1,history=history,training_loss=losses,
                                   metric="macro_f1" if protocol=="B2" else "f1",domains=names))
    net.load_state_dict(torch.load(out/"best.pth",map_location="cpu",weights_only=True))
    if method=="softshape":
        net.epoch = best
    if abs(validate()-history[best])>1e-10:
        raise ValueError("Cannot replay validation winner")
    xt, yt = split(folder, "test")
    np.savez_compressed(out/"predictions.npz",y=yt.numpy(),prob=predict(net,xt))


def task(data, dest, protocol, method, seed, fold, adapters, sklearn_python):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if adapters:
        from neural import adapters as install
        install(adapters)
    folder = data/protocol
    if fold!="all":
        folder /= "fold_"+fold
    out = dest/method/str(seed)/fold
    out.mkdir(parents=True,exist_ok=False)
    save(out/"config.json",dict(protocol=protocol,method=method,seed=seed,fold=fold,torch=str(torch.__version__)))
    if method=="jamshield":
        import subprocess
        from jamshield_offline import arrays,recurrent
        recurrent(out,seed,*arrays(folder,"train"),*arrays(folder,"val"),folder)
        subprocess.run([sklearn_python,str(HERE/"jamshield_offline.py"),"offline",
                        "--runs",str(dest/method),"--data",str(folder),"--seed",str(seed)],check=True)
    else:
        fit(folder,out,protocol,fold,method)
    with np.load(out/"predictions.npz",allow_pickle=False) as z:
        cm = matrix(z["y"],z["prob"]>=.5,2)
    save(out/"confusion.json",cm)
    return method,seed,fold,score(cm,protocol!="B2")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol",choices=FOLDS)
    p.add_argument("--data",type=Path,default=Path("local_data"))
    p.add_argument("--out",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--method",nargs="+",choices=[*NAMES,"all"],default=["tic"])
    p.add_argument("--adapters",type=Path,help="Trusted WORK containing local_adapters/")
    p.add_argument("--sklearn-python",default=sys.executable)
    a = p.parse_args()
    methods = [m for m in NAMES if m!=("aptf_cdann" if a.protocol=="A" else "jamshield")]
    if a.method!=["all"]:
        if len(set(a.method))!=len(a.method) or not set(a.method)<=set(methods):
            p.error("Invalid or duplicate methods for this protocol")
        methods = a.method
    for fold in FOLDS[a.protocol]:
        path = a.data/a.protocol
        if fold!="all":
            path /= "fold_"+fold
        for part in ("train","val","test"):
            for suffix in ("X","y"):
                if not (path/(part+"_data")/(part+"_"+suffix+".npy")).is_file():
                    p.error("Prepare JamShield first: python experiments/public/prepare.py --raw DIR")
    for name in set(methods)&{"aptf","aptf_cdann","softshape","timemixer"}:
        file = (a.adapters or HERE)/"local_adapters"/(name.split("_")[0]+".py")
        if not file.is_file():
            p.error("Run experiments/public/prepare_adapters.py first: missing "+file.name)
    dest = a.out or Path("results")/a.protocol/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True,exist_ok=False)
    grid = [(m,s,f) for m in methods for f in FOLDS[a.protocol] for s in SEEDS]
    scores = {}
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="1"
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(task,a.data,dest,a.protocol,*job,a.adapters,a.sklearn_python) for job in grid]
        for future in as_completed(futures):
            m,s,f,v = future.result()
            scores[m,s,f] = v
            print(f"{len(scores)}/{len(grid)} {m} seed={s} fold={f}: {v:.6f}",flush=True)
    if set(scores)!=set(grid):
        raise ValueError("Incomplete grid")
    with (dest/"scores.csv").open("x",newline="",encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["method","seed42","seed43","seed44","mean","sample_sd","source"])
        for m in methods:
            values = [mean(scores[m,s,f] for f in FOLDS[a.protocol]) for s in SEEDS]
            writer.writerow([NAMES[m],*values,mean(values),stdev(values),"fresh_train"])
            print(f"{NAMES[m]} {mean(values):.6f} SD {stdev(values):.6f}")
    print(dest)


if __name__=="__main__":
    main()
