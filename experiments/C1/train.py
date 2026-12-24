"""C1 comparison on shared event features, without an additive event prior."""
import argparse
import json
import random
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
from archived import matrix
from neural import adapters, build_baseline
from report import score
from model.TIC_Former import BASELINES, TIC_Former
from utils.cond_supcon_strong import StrengthenedSupConLoss
from utils.losses import minimax_kl_loss


def inputs(root, split):
    with np.load(root/"local_data"/"v21"/"C1"/"all"/(split+".npz")) as z:
        x,y,d = z["x"],z["y"],z["d"]
    if x.shape!=(len(y),10,36) or not np.isfinite(x).all() or set(d)!=set(range(4)):
        raise ValueError("Wrong C1 event partition")
    return torch.from_numpy(x), torch.LongTensor(y), torch.LongTensor(d)


@torch.inference_mode()
def evaluate(net, split):
    x,y,_ = split
    net.eval()
    order = torch.randperm(len(x),generator=torch.Generator().manual_seed(1701))
    z = torch.empty(len(x),8)
    for idx in order.split(128):
        z[idx] = net(x[idx])["logits"]
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite logits")
    alarm = z[:, :2].softmax(1)[:, 1] >= .5
    return matrix(y.numpy(),(alarm*(z[:, 2:].argmax(1)+1)).numpy(),7)


def train(net, method, source, val, path):
    x,y,d = source
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,18,eta_min=.0002)
    contrast = StrengthenedSupConLoss(temperature=.07,ignore_index=-1,beta=3)
    best, history = -1, []
    for ep in range(18):
        net.train()
        if method=="softshape":
            net.epoch = ep
        if method=="tic":
            net.set_grl(ep>=3,.1*min(ep/10,1))
        ids = torch.arange(ep%3,len(x),3)
        for ix in ids[torch.randperm(len(ids))].split(128):
            opt.zero_grad(set_to_none=True)
            labels, domains = y[ix],d[ix]
            res = net(x[ix],labels) if method=="tic" else net(x[ix])
            z = res["logits"]
            jam = labels>0
            alarm = F.cross_entropy(z[:,:2],jam.long(),reduction="none")
            kind = F.cross_entropy(z[:,2:],labels-1,ignore_index=-1,reduction="none")
            ce = alarm+kind*len(labels)/jam.sum().clamp_min(1)
            if method=="tic":
                loss = ce.mean()+.05*contrast(res["proj_feat"],labels,domains)+res["loss_gate"]
                if ep>=3:
                    loss = loss+F.cross_entropy(res["logits_bg"],domains)
                if ep>=5:
                    loss = loss+.2*ep/18*torch.stack([
                        minimax_kl_loss(p,s.detach()).mean()
                        for p,s in zip(res["prior"],res["series"])]).mean()
            else:
                loss = net.objective(res,ce,domains,labels)
            if not torch.isfinite(loss):
                raise ValueError("Invalid loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
        sched.step()
        value = score(evaluate(net,val))
        history.append(value)
        if value > best:
            best,chosen = value,ep
            torch.save(net.state_dict(),path/"best.pth")
        elif ep-chosen>=6:
            break
    (path/"selection.json").write_text(json.dumps(dict(epoch=chosen+1,val=best,history=history)))


def run(job):
    root,out,method,seed,phase = job
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    adapters(root)
    net = TIC_Former.for_protocol("C1") if method=="tic" else build_baseline(method,36)
    path = out/method/str(seed)
    val = inputs(root,"val")
    if phase=="fit":
        path.mkdir(parents=True,exist_ok=False)
        train(net,method,inputs(root,"train"),val,path)
    selection = json.loads((path/"selection.json").read_text())
    net.load_state_dict(torch.load(path/"best.pth",map_location="cpu",weights_only=True))
    if method=="softshape":
        net.epoch = selection["epoch"]-1
    value = score(evaluate(net,val))
    if abs(value-selection["val"])>1e-9:
        raise ValueError("Validation mismatch")
    if phase=="verify":
        return evaluate(net,inputs(root,"test"))
    if phase=="test":
        cm = evaluate(net,inputs(root,"test"))
        value = score(cm)
        if not (path/"counts.json").exists() and not (path/"test.json").exists():
            (path/"counts.json").write_text(json.dumps(cm))
        elif (path/"counts.json").exists():
            if cm != json.loads((path/"counts.json").read_text()):
                raise ValueError("Test replay mismatch")
        elif cm != json.loads((path/"test.json").read_text())["counts"]:
            raise ValueError("Test replay mismatch")
    print(method,seed,phase,round(value,6),flush=True)
    return method,value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--method",choices=("tic",*BASELINES))
    p.add_argument("--replay",action="store_true")
    a = p.parse_args()
    methods = [a.method] if a.method else ["tic",*BASELINES]
    if not a.replay:
        a.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(a.workers) as pool:
        for phase in (["test"] if a.replay else ["fit","test"]):
            jobs = [(a.workspace.resolve(),a.out,m,s,phase) for m in methods for s in (42,43,44)]
            results = list(pool.map(run,jobs))
            for m in methods:
                print(phase,m,np.mean([v for key,v in results if key==m]))


if __name__=="__main__":
    main()
