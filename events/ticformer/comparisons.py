"""Compact joint-output comparisons for the C protocols."""
from importlib import import_module
from itertools import combinations
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F
from utils.grl import GRL


ARCHIVE={"dlinear":"DLinear","itransformer":"iTransformer","timesnet":"TimesNet"}
DG=("transformer","vrex","coral","groupdro","cdann")


class Adapter(nn.Module):
    def __init__(self,name,channels,*,width=32,heads=4,layers=1,ff=96,
                 classes=8,domains=4,moving_avg=5,aptf_resnet=False):
        super().__init__()
        self.name=name
        if name in ("aptf","aptf_cdann"):
            from local_adapters.aptf import FCN, ResNet
            self.net=(ResNet if aptf_resnet else FCN)(classes,4,channels)
            if name=="aptf_cdann":
                self.conditions = 7 if classes == 8 else classes
                self.domain=nn.Sequential(nn.Linear(128+self.conditions,64),nn.GELU(),nn.Linear(64,domains))
                self.reverse=GRL(.1)
        elif name=="softshape":
            from local_adapters.softshape import SoftShapeNet
            self.epoch = 0
            self.net=SoftShapeNet(10,4,channels,128,.5,2,classes,num_experts=8,stride=2)
        elif name=="seed":
            # The historical SEED-TSC adaptation uses k=3 for T=10.
            layers=[]
            for inputs,outputs in ((channels,16),(16,32)):
                layers.extend([nn.Conv1d(inputs,outputs,3),nn.BatchNorm1d(outputs),
                               nn.ReLU(),nn.MaxPool1d(2),nn.Dropout(.5)])
            self.net=nn.Sequential(*layers,nn.Flatten(),nn.Linear(32,classes))
        else:
            cfg=SimpleNamespace(task_name="classification",seq_len=10,label_len=0,
                pred_len=0,enc_in=channels,dec_in=channels,c_out=classes,num_class=classes,
                d_model=width,n_heads=heads,e_layers=layers,d_ff=ff,factor=3,dropout=.1,
                moving_avg=moving_avg,top_k=2,num_kernels=2,embed="timeF",freq="h",
                activation="gelu",output_attention=False)
            if name=="timemixer":
                from local_adapters.timemixer import Model
                vars(cfg).update(channel_independence=0,decomp_method="moving_avg",use_norm=1,
                                 down_sampling_layers=1,down_sampling_window=2,
                                 down_sampling_method="avg",use_future_temporal_feature=0,d_layers=1)
                self.net=Model(cfg)
            else:
                self.net=import_module("baseline_model."+ARCHIVE[name]).Model(cfg)

    def forward(self,x):
        if self.name=="aptf_cdann":
            h=self.net.get_htensor(x.transpose(1,2))
            seg=self.net.stpool(h,"avg").flatten(1)
            pooled=self.net.gtpool(h,"avg")
            alpha=self.net.logit_balance.sigmoid()
            logits=alpha*self.net.fc_seg(self.net.head_dropout(seg))
            logits=logits+(1-alpha)*self.net.fc_global(self.net.head_dropout(pooled))
            return dict(logits=logits,features=pooled)
        if self.name=="aptf":
            logits=self.net(x)
        elif self.name=="softshape":
            logits,_=self.net(x.transpose(1,2).contiguous(),num_epoch_i=self.epoch,warm_up_epoch=50)
        elif self.name=="seed":
            logits=self.net(x.transpose(1,2))
        else:
            logits=self.net(x,x.new_ones(x.shape[:2]),None,None)
        return {"logits":logits}

    def objective(self,result,ce,d,y):
        if self.name!="aptf_cdann":
            return ce.mean()
        z=torch.cat([self.reverse(result["features"]),F.one_hot(y,self.conditions).float()],dim=-1)
        return ce.mean()+F.cross_entropy(self.domain(z),d)


class Transformer(nn.Module):
    def __init__(self,name,channels,*,width=48,heads=4,layers=2,ff=96,classes=8):
        super().__init__()
        self.name=name
        self.input=nn.Linear(channels,width)
        self.position=nn.Parameter(torch.randn(1,10,width)*.02)
        layer=nn.TransformerEncoderLayer(width,heads,ff,.1,activation="gelu",batch_first=True)
        self.net=nn.TransformerEncoder(layer,layers)
        self.output=nn.Linear(width,classes)
        self.conditions = 7 if classes == 8 else classes
        if name=="cdann":
            self.adversary=nn.Sequential(nn.Linear(width+self.conditions,width),nn.GELU(),nn.Linear(width,4))
            self.reverse=GRL(.1)
        self.register_buffer("log_weights",torch.zeros(4))

    def forward(self,x):
        feat=self.net(self.input(x)+self.position).mean(1)
        return dict(logits=self.output(feat),features=feat)

    def objective(self,result,ce,d,y):
        if self.name=="transformer":
            return ce.mean()
        feat=result["features"]
        if self.name=="cdann":
            features=torch.cat([self.reverse(feat),F.one_hot(y,self.conditions).float()],dim=-1)
            return ce.mean()+F.cross_entropy(self.adversary(features),d)
        groups=d.unique()
        risks=torch.stack([ce[d==g].mean() for g in groups])
        if self.name=="vrex":
            return ce.mean()+risks.var(unbiased=False)
        if self.name=="groupdro":
            self.log_weights[groups]+=.01*risks.detach()
            return self.log_weights[groups].softmax(0)@risks
        cov=[]
        for g in groups:
            z=feat[d==g]
            if len(z)>1:
                z=z-z.mean(0)
                cov.append(z.T@z/(len(z)-1))
        penalty=[(a-b).square().mean() for a,b in combinations(cov,2)]
        return ce.mean()+(torch.stack(penalty).mean() if penalty else 0.)


def build_baseline(name,channels):
    if name in DG:
        return Transformer(name,channels)
    if name in ARCHIVE or name in ("seed","timemixer","softshape","aptf","aptf_cdann"):
        return Adapter(name,channels)
    raise ValueError(f"Unsupported comparison: {name}")
