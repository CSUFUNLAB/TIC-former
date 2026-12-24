"""Shared two-head training on the portable C1/C2 partitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ticformer.stability import fit_source,transform

from run import (TIC_Former, StrengthenedSupConLoss, binary, f1_score,
                 minimax_kl_loss, read_split, set_seed)


FOLDS = ("fold_bg2M", "fold_bg10M", "fold_bg20M", "fold_bg35M")
PHY = [1,2,5,6,7,8,24,25,26,29,30,31]
MAC = [3,4,*range(9,19),27,28,32,33,34,35]
APP = [19,20,21,22,23,36]
ORDER = PHY + MAC + APP  # No elapsed capture time.


def load_part(folder, part, held, include_time=False, window_time=False, fluctuation=False,
              signal=None):
    x,y,d = read_split(folder,part)
    allowed = set(range(4)) if held is None else (
        {held} if part=="test" else set(range(4))-{held})
    if x.shape != (len(y),10,37) or not np.isfinite(x).all():
        raise ValueError("Expected finite 10 x 37 windows")
    if set(np.unique(d))!=allowed or set(np.unique(y))!=set(range(7)):
        raise ValueError(f"Unexpected load or class in {folder}/{part}")
    if signal is not None:
        from ticformer.window_evidence import fit_radio,transform_radio
        from verify_windows import NAMES,LOADS
        if not include_time or fluctuation or (held is None)!=bool(window_time):
            raise ValueError("Use the protocol-specific time convention for radio features")
        metadata = json.loads((folder/"metadata.json").read_text())
        expected = None if held is None else "bg"+LOADS[held]
        if metadata["feature_names"]!=NAMES or metadata["holdout_domain"]!=expected:
            raise ValueError("Wrong radio schema or fold")
        with np.load(folder/"scaler.npz") as stats:
            mean,scale = stats["mean"],stats["scale"]
        train,labels,domains = (x,y,d) if part=="train" else read_split(folder,"train")
        if set(domains)!=set(range(4))-{held} or set(labels)!=set(range(7)):
            raise ValueError("Invalid signal training domains")
        fit = fit_radio(train,mean,scale,signal)
        x = transform_radio(x,mean,scale,signal,fit)
    if fluctuation:
        from ticformer.source_views import family_fluctuations
        if part=="train":
            train,=family_fluctuations(x)
            changed=train
        else:
            train,changed=family_fluctuations(read_split(folder,"train")[0],x)
        block=train[:,:,29:34].reshape(-1,5).astype(float)
        scale=block.std(0)
        delta=changed[:,:,29:34]-block.mean(0)
        changed[:,:,29:34]=np.divide(delta,scale,where=scale>1e-10,out=np.zeros_like(delta))
        x=changed
    if window_time:
        if not include_time:
            raise ValueError("Window-relative time needs the 37th feature")
        # Undo the source scaling on differences, not absolute capture time.
        with np.load(folder/"scaler.npz") as stats:
            seconds = (x[:, :, 0].astype(np.float64) - x[:, :1, 0]) * stats["scale"][0]
        if np.any(np.diff(seconds, axis=1) < -1e-5):
            raise ValueError("Non-monotonic capture time")
        x[:, :, 0] = seconds
    # Bound extreme standardized ratios without fitting on the target domain.
    order = ORDER + [0] if include_time else ORDER
    x = np.ascontiguousarray(np.arcsinh(x[:,:,order]),dtype=np.float32)
    return torch.from_numpy(x),torch.LongTensor(y),torch.LongTensor(d)


def build(a):
    # Optional acquisition time is appended as context in the last input block.
    extra = int(getattr(a,"include_time",False))
    channels = len(ORDER)+extra
    if a.method not in ("tic","tic_stats"):
        from ticformer.comparisons import build_baseline
        return build_baseline(a.method,channels).to(a.device)
    net=TIC_Former(win_size=10,enc_in=channels,c_out=8,num_bg_classes=4,
        d_model=32,n_heads=4,e_layers=1,d_ff=96,dropout=.1,patch_len=8,
        stride=2 if getattr(a,"tic_variant","legacy") in ("tail","both") else 4,
        phy_len=len(PHY),mac_len=len(MAC),app_len=len(APP)+extra,use_csa=False,
        use_gated_fusion=True,lambda_gate=.001)
    if a.method=="tic_stats":
        net=WindowResidual(net)
    elif getattr(a,"tic_variant","legacy") in ("conditional","both"):
        from ticformer.c2_conditional import ConditionalTIC
        net=ConditionalTIC(net)
    return net.to(a.device)


class WindowResidual(torch.nn.Module):
    """Exploratory branch: use only the same ten records at inference."""
    def __init__(self,encoder):
        super().__init__()
        self.encoder=encoder
        self.head=torch.nn.Sequential(torch.nn.BatchNorm1d(5*len(ORDER)),
            torch.nn.Linear(5*len(ORDER),128),torch.nn.GELU(),torch.nn.Dropout(.15),
            torch.nn.Linear(128,64),torch.nn.GELU(),torch.nn.Linear(64,8))

    def set_grl(self,*args):
        self.encoder.set_grl(*args)

    def forward(self,x):
        stats=torch.cat([x.mean(1),x.std(1),x.amin(1),x.amax(1),
                         x.diff(dim=1).abs().mean(1)],dim=1)
        out=self.encoder(x)
        out["logits"]=out["logits"]+self.head(stats)
        return out


def calibrate(y,prob):
    order=np.argsort(-prob,kind="stable")
    ends=np.r_[np.flatnonzero(np.diff(prob[order])),len(y)-1]
    positives=y[order]>0
    scores=2*positives.cumsum()[ends]/(positives.sum()+ends+1)
    return float(prob[order[ends[np.argmax(scores)]]])


def losses(logits,y,clean_weight=1.):
    jam=y>0
    alarm=F.cross_entropy(logits[:,:2],jam.long(),reduction="none")
    if clean_weight!=1.:
        weights=torch.where(jam,1.,clean_weight)
        alarm=alarm*weights/weights.mean()
    kinds=F.cross_entropy(logits[:,2:],y-1,ignore_index=-1,reduction="none")
    return alarm+kinds*len(y)/jam.sum().clamp_min(1)


@torch.inference_mode()
def infer(model,x,a):
    model.eval()
    logits=torch.cat([model(b.to(a.device))["logits"].cpu() for b in x.split(a.batch)])
    return logits[:,:2].softmax(-1)[:,1].numpy(),logits[:,2:].argmax(1).numpy()+1


def metrics(y,prob,kind,threshold=.5):
    jam=y>0
    alarm=(prob>=threshold).astype(int)
    pred=alarm*kind
    stats=binary(jam.astype(int),alarm)
    return dict(alarm_f1=stats["f1"],far=stats["far"],fnr=stats["fnr"],
                type_mf1=f1_score(y[jam],kind[jam],labels=range(1,7),average="macro"),
                e2e_mf1=f1_score(y,pred,labels=range(7),average="macro"),
                e2e_acc=float((y==pred).mean()))


def fit(a,model,folder,held,out):
    train=load_part(folder,"train",held)
    xval,yval,_=load_part(folder,"val",held)
    if a.stable:
        params=fit_source(*train)
        torch.save(params,out/"source.pth")
        train=(transform(train[0],params),*train[1:])
        xval=transform(xval,params)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.0002)
    contrast=StrengthenedSupConLoss(temperature=.07,ignore_index=-1,beta=3)
    best=-1
    history=[]
    for ep in range(a.epochs):
        model.train()
        if a.method in ("tic","tic_stats"):
            model.set_grl(ep>=3,.1*min(ep/10,1))
        # Cycle through disjoint offsets of highly overlapping source windows.
        ids=torch.arange(ep%a.step,len(train[1]),a.step)
        ids=ids[torch.randperm(len(ids))]
        for idx in ids.split(a.batch):
            x,y,d=(v[idx].to(a.device) for v in train)
            opt.zero_grad(set_to_none=True)
            result=model(x)
            ce=losses(result["logits"],y,a.clean_weight)
            loss=ce.mean()
            if a.method in ("tic","tic_stats"):
                loss=loss+.05*contrast(result["proj_feat"],y,d)+result["loss_gate"]
                if ep>=3:
                    loss=loss+F.cross_entropy(result["logits_bg"],d)
                if ep>=5:
                    loss=loss+.2*ep/a.epochs*torch.stack([
                        minimax_kl_loss(p,s.detach()).mean()
                        for p,s in zip(result["prior"],result["series"])]).mean()
            elif hasattr(model,"objective"):
                loss=model.objective(result,ce,d,y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
        sched.step()
        row=metrics(yval.numpy(),*infer(model,xval,a))
        score=row["e2e_mf1"]
        history.append(row)
        print(folder.name,a.method,ep+1,"val",round(score,5),flush=True)
        if score>best:
            best=score
            epoch=ep+1
            torch.save(model.state_dict(),out/"best.pth")
        elif ep+1-epoch>=a.patience:
            break
    write(out/"validation.json",dict(best_epoch=epoch,history=history))


def write(path,data):
    path.write_text(json.dumps(data,indent=2),encoding="utf-8")


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["fit","evaluate"])
    p.add_argument("protocol",choices=["C1","C2"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--runs",type=Path,default=Path("local_runs/self"))
    p.add_argument("--method",default="tic")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=18)
    p.add_argument("--step",type=int,default=3)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--patience",type=int,default=6)
    p.add_argument("--threads",type=int,default=5)
    p.add_argument("--device",default="cpu")
    p.add_argument("--stable",action="store_true")
    p.add_argument("--clean-weight",type=float,default=1.,
                   help="Relative weight of normal samples in alarm CE only")
    a=p.parse_args(argv)
    if not np.isfinite(a.clean_weight) or a.clean_weight<=0:
        p.error("Use a finite, positive clean weight")
    if a.method not in ("tic","tic_stats"):
        from ticformer.comparisons import ARCHIVE,DG
        if a.method not in (*ARCHIVE,*DG,"seed","timemixer","softshape","aptf","aptf_cdann"):
            p.error("Unsupported baseline")
    if min(a.epochs,a.step,a.batch,a.patience,a.threads)<1:
        p.error("Run settings must be positive")
    torch.set_num_threads(a.threads)
    root=a.runs/f"{a.protocol}_{a.method}_{a.seed}"
    cfg={k:v for k,v in vars(a).items() if k not in ("action","runs","data")}
    if not a.stable:
        cfg.pop("stable")
    if a.clean_weight==1.:
        cfg.pop("clean_weight")
    if a.action=="fit":
        root.mkdir(parents=True,exist_ok=False)
        write(root/"config.json",cfg)
    elif json.loads((root/"config.json").read_text())!=cfg:
        raise ValueError("Use the same run configuration for evaluation")
    rows={}
    calibrated={}
    for held in ([None] if a.protocol=="C1" else range(4)):
        name="C1" if held is None else FOLDS[held]
        folder=a.data if held is None else a.data/name
        out=root/name
        set_seed(a.seed)
        model=build(a)
        if a.action=="fit":
            out.mkdir()
            fit(a,model,folder,held,out)
            continue
        if not (out/"validation.json").is_file():
            raise RuntimeError(f"Training not complete: {out}")
        model.load_state_dict(torch.load(out/"best.pth",map_location=a.device,weights_only=True))
        if a.stable:
            params=torch.load(out/"source.pth",weights_only=True)
        if a.method=="transformer":
            xv,yv,_=load_part(folder,"val",held)
            if a.stable:
                xv=transform(xv,params)
            threshold=calibrate(yv.numpy(),infer(model,xv,a)[0])
            write(out/"threshold.json",dict(source_val_threshold=threshold))
        x,y,d=load_part(folder,"test",held)
        if a.stable:
            x=transform(x,params)
        prob,kind=infer(model,x,a)
        y,d=y.numpy(),d.numpy()
        rows[name]=metrics(y,prob,kind)
        if a.method=="transformer":
            calibrated[name]=metrics(y,prob,kind,threshold)
        np.savez_compressed(out/"predictions.npz",y=y,domain=d,alarm_prob=prob,type_pred=kind)
        if held is None:
            write(out/"domains.json",{FOLDS[i]:metrics(y[d==i],prob[d==i],kind[d==i]) for i in range(4)})
    if calibrated:
        write(root/"calibrated.json",dict(folds=calibrated,mean={
            k:float(np.mean([v[k] for v in calibrated.values()])) for k in rows[name]}))
    if rows:
        mean={k:float(np.mean([v[k] for v in rows.values()])) for k in next(iter(rows.values()))}
        write(root/"metrics.json",dict(folds=rows,mean=mean))
        print(root,mean)


if __name__=="__main__":
    main()
