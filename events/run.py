"""Run original TIC-Former architecture with explicit train and replay modes."""
import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from ticformer.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from ticformer.counters import fit_counters, transform
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Keep the research implementation unchanged and use a thin portable driver.
sys.path.insert(0, str(Path(__file__).resolve().parent/"historical"))
from model.TIC_Former import TIC_Former
from utils.cond_supcon_strong import StrengthenedSupConLoss
from utils.losses import minimax_kl_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_split(folder, part):
    root = folder / (part+"_data")
    return tuple(np.load(root/(part+"_"+k+".npy"),allow_pickle=False) for k in ("X","y","y_bg"))


def source_data(folder):
    train=read_split(folder,"train")
    if (folder/"val_data"/"val_X.npy").exists():
        val=read_split(folder,"val")
    else:
        from sklearn.model_selection import train_test_split
        tr,va=train_test_split(np.arange(len(train[1])),test_size=.2,random_state=42,stratify=train[1])
        train,val=tuple(x[tr] for x in train),tuple(x[va] for x in train)
    return train,val


def split_data(folder):
    return (*source_data(folder),read_split(folder,"test"))


def loader(data,batch,shuffle=False):
    x,y,d=data
    return DataLoader(TensorDataset(torch.as_tensor(x,dtype=torch.float32),
        torch.as_tensor(y,dtype=torch.long),torch.as_tensor(d,dtype=torch.long)),
        batch_size=batch, shuffle=shuffle, drop_last=False)


def make_model(a, x, classes, domains, weights=None):
    t,f=x.shape[1:]
    width,heads,layers,ff=a.width,a.heads,a.layers,a.ff
    metric,gate,csa=not a.no_metric,not a.no_gate,a.csa
    patch,stride=a.patch,a.stride
    if weights is not None:
        width=weights["embedding.value_embedding.tokenConv.weight"].shape[0]
        ff=weights["temporal_stream.encoder.attn_layers.0.conv1.weight"].shape[0]
        heads=weights["temporal_stream.encoder.attn_layers.0.attention.sigma_net.mlp.2.bias"].numel()
        layers=len({k.split(".")[3] for k in weights if k.startswith("temporal_stream.encoder.attn_layers.")})
        metric=any(k.startswith("metric_stream.") for k in weights)
        gate=any(k.startswith("gate_net.") for k in weights)
        csa=any(k.startswith("csa_layer.") for k in weights)
        if metric:
            patch=weights["metric_stream.patch_embedding.patch_proj.weight"].shape[1]
            npatches=weights["metric_stream.patch_embedding.aggregator.0.weight"].shape[1]//width
            if npatches>1:
                stride=(t-patch)//(npatches-1)
        classes=weights["cls_head.weight"].shape[0]
        domains=weights["bg_cls_head.2.weight"].shape[0]
    # Public checkpoint metadata used ALL->all PHY for F != 38.
    # For self-collected windows the historical runner used contiguous branch
    # lengths 9/13/10; extend APP to retain all 37 features rather than drop 5.
    groups=(f,0,0) if a.protocol in ("A","B1","B2") else (9,13,f-22)
    model=TIC_Former(win_size=t,enc_in=f,c_out=classes,num_bg_classes=domains,
        d_model=width,n_heads=heads,e_layers=layers,d_ff=ff,dropout=a.dropout,
        patch_len=patch,stride=stride,phy_len=groups[0],mac_len=groups[1],app_len=groups[2],
        use_var_domain=metric,use_csa=csa,use_gated_fusion=gate,lambda_gate=.001)
    if weights is not None:
        model.load_state_dict(weights,strict=True)
    return model.to(a.device)


def predict(model,data,a):
    model.eval()
    result=[]
    with torch.inference_mode():
        for x,_,_ in loader(data,a.batch):
            result.append(model(x.to(a.device))["logits"].softmax(dim=-1).cpu().numpy())
    return np.concatenate(result)


def train_stage(a,train,val,classes,domains,output):
    model=make_model(a,train[0],classes,domains)
    cls_loss=nn.CrossEntropyLoss()
    supcon=StrengthenedSupConLoss(temperature=.07,ignore_index=-1,beta=3)
    optimizer=torch.optim.AdamW if a.adamw else torch.optim.Adam
    opt=optimizer(model.parameters(),lr=a.lr,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=10,gamma=.5)
    best=-1
    bad=0
    for ep in range(a.epochs):
        model.train()
        progress=ep/max(1,a.epochs-1)
        grl_on=a.bg>0 and ep>=a.grl_warmup and domains>1
        model.set_grl(grl_on,a.grl_max*(2/(1+math.exp(-10*progress))-1) if grl_on else 0)
        aux=a.aux*max(0,(ep-a.aux_warmup)/max(1,a.epochs-a.aux_warmup))
        losses=[]
        for x,y,d in loader(train,a.batch,True):
            x,y,d=x.to(a.device),y.to(a.device),d.to(a.device)
            opt.zero_grad(set_to_none=True)
            out=model(x)
            loss=cls_loss(out["logits"],y)
            if grl_on:
                loss=loss+a.bg*cls_loss(out["logits_bg"],d)
            if a.con>0 and domains>1:
                loss=loss+a.con*supcon(out["proj_feat"],y,d)
            if aux>0 and len(out["prior"]):
                loss=loss+aux*torch.stack([minimax_kl_loss(p,s.detach()).mean()
                    for p,s in zip(out["prior"],out["series"])]).mean()
            if out.get("loss_gate") is not None:
                loss=loss+out["loss_gate"]
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        prob=predict(model,val,a)
        pred=(prob[:,1]>=.5).astype(int) if classes==2 else prob.argmax(1)
        score=f1_score(val[1],pred,average="binary" if classes==2 and a.protocol!="B2" else "macro",zero_division=0)
        print(f"{output.name} epoch {ep+1}/{a.epochs} loss={np.mean(losses):.4f} source_val_f1={score:.4f}",flush=True)
        if score>best:
            best=score
            bad=0
            torch.save(model.state_dict(),output)
        else:
            bad+=1
            if bad>=a.patience:
                break
    model.load_state_dict(torch.load(output,map_location=a.device,weights_only=True))
    return model


def subset(data, mask, labels):
    return data[0][mask],labels,data[2][mask]


def binary(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(acc=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),
        recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),
        macro_f1=f1_score(y,p,average="macro",labels=[0,1],zero_division=0),
        far=float(fp/max(1,fp+tn)),fnr=float(fn/max(1,fn+tp)))


def run_fold(a,folder,out):
    if a.validation_only:
        train,val=source_data(folder)
        if a.counter_norm:
            stats=fit_counters(*train[:2])
            np.savez(out/"counters.npz",**stats)
            train,val=transform(train,stats),transform(val,stats)
        model=train_stage(a,train,val,2,int(train[2].max())+1,out/"best_model.pth")
        prob=predict(model,val,a)[:,1]
        np.savez_compressed(out/"validation.npz",y=val[1],prob=prob)
        return binary(val[1],(prob>=.5).astype(int))
    train,val,test=split_data(folder)
    if a.limit_train:
        rng=np.random.default_rng(a.seed)
        ids=rng.choice(len(train[1]),min(len(train[1]),a.limit_train),replace=False)
        train=tuple(v[ids] for v in train)
    domains=int(train[2].max())+1
    if a.protocol in ("A","B1","B2"):
        if a.checkpoint:
            root=a.checkpoint
            file=root if root.is_file() else root/folder.name/"best_model.pth"
            if not file.is_file():
                raise FileNotFoundError(file)
            stats_path=file.with_name("counters.npz")
            if stats_path.exists() != a.counter_norm:
                raise ValueError("Checkpoint preprocessing mismatch: check --counter-norm")
            if a.counter_norm:
                with np.load(stats_path) as stats:
                    test=transform(test,stats)
            weights=torch.load(file,map_location="cpu",weights_only=True)
            model=make_model(a,test[0],2,domains,weights)
        else:
            model=train_stage(a,train,val,2,domains,out/"binary.pth")
        prob=predict(model,test,a)[:,1]
        pred=(prob>=.5).astype(int)
        result=binary(test[1],pred)
        result["paper_f1"]=result["macro_f1"] if a.protocol=="B2" else result["f1"]
        np.savez_compressed(out/"predictions.npz",y=test[1],pred=pred,prob=prob)
        return result
    def bin_data(data):
        return data[0],(data[1]!=0).astype(np.int64),data[2]
    alarm=train_stage(a,bin_data(train),bin_data(val),2,domains,out/"stage1.pth")
    def jam(data):
        mask=data[1]!=0
        return subset(data,mask,data[1][mask]-1)
    type_model=train_stage(a,jam(train),jam(val),6,domains,out/"stage2.pth")
    prob=predict(alarm,test,a)[:,1]
    pred=(prob>=.5).astype(int)
    type_pred=predict(type_model,test,a).argmax(1)+1
    final=np.where(pred==1,type_pred,0)
    y=test[1]
    result=binary((y!=0).astype(int),pred)
    def full_metrics(mask):
        valid=mask & (y!=0)
        return dict(type_mf1=f1_score(y[valid],type_pred[valid],labels=list(range(1,7)),average="macro",zero_division=0),
            e2e_mf1=f1_score(y[mask],final[mask],labels=list(range(7)),average="macro",zero_division=0),
            e2e_acc=accuracy_score(y[mask],final[mask]))
    result.update(full_metrics(np.ones(len(y),dtype=bool)))
    for d in np.unique(test[2]):
        result["domain_"+str(d)]=full_metrics(test[2]==d)
    np.savez_compressed(out/"predictions.npz",y=y,alarm_pred=pred,alarm_prob=prob,type_pred=type_pred,e2e_pred=final,domain=test[2])
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--protocol",choices=["A","B1","B2","C1","C2"],required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--fold")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--patience",type=int,default=15)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--lr",type=float,default=None)
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--layers",type=int,default=2)
    p.add_argument("--ff",type=int,default=512)
    p.add_argument("--dropout",type=float,default=.1)
    p.add_argument("--patch",type=int,default=8)
    p.add_argument("--stride",type=int,default=4)
    p.add_argument("--bg",type=float,default=None)
    p.add_argument("--con",type=float,default=None)
    p.add_argument("--aux",type=float,default=1.)
    p.add_argument("--grl-max",type=float,default=.1)
    p.add_argument("--grl-warmup",type=int,default=3)
    p.add_argument("--aux-warmup",type=int,default=10)
    p.add_argument("--no-metric",action="store_true")
    p.add_argument("--no-gate",action="store_true")
    p.add_argument("--csa",action="store_true")
    p.add_argument("--adamw",action="store_true")
    p.add_argument("--counter-norm",action="store_true",help="B2 RAW37: normal-training counter deviations")
    p.add_argument("--validation-only",action="store_true",help="Fit using only public train/val; never open test arrays")
    p.add_argument("--limit-train",type=int,default=0,help="Smoke test only: cap train windows")
    a=p.parse_args()
    public=a.protocol in ("A","B1","B2")
    if a.counter_norm and (a.protocol!="B2" or not (a.validation_only or a.checkpoint)):
        p.error("--counter-norm requires B2 --validation-only or B2 --checkpoint")
    if a.validation_only and (not public or a.checkpoint or a.limit_train):
        p.error("--validation-only requires a full public training run without --checkpoint")
    if a.lr is None: a.lr=.001 if public else .0002
    if a.bg is None: a.bg=0. if public else 1.
    if a.con is None: a.con=0. if public else .1
    if a.checkpoint and not public: p.error("Only binary checkpoint replay is supported")
    if a.device.startswith("cuda") and not torch.cuda.is_available(): p.error("CUDA unavailable")
    torch.set_num_threads(a.threads)
    folders=sorted(a.data.glob("fold_*")) if a.protocol in ("B1","B2","C2") else [a.data]
    if a.fold: folders=[f for f in folders if f.name==a.fold]
    if not folders: p.error("No matching folds")
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"config.json").write_text(json.dumps(vars(a),default=str,indent=2),encoding="utf-8")
    results=[]
    for folder in folders:
        set_seed(a.seed)
        out=a.out/folder.name
        out.mkdir()
        result=run_fold(a,folder,out)
        result["fold"]=folder.name
        results.append(result)
        print(json.dumps(result,indent=2),flush=True)
    scalar_keys=[k for k,v in results[0].items() if isinstance(v,(int,float))]
    report={"seed":a.seed,"folds":results,"mean":{k:float(np.mean([x[k] for x in results])) for k in scalar_keys}}
    filename="validation.json" if a.validation_only else "metrics.json"
    (a.out/filename).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report["mean"],indent=2))


if __name__=="__main__":
    main()


