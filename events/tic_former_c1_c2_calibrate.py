"""Post-hoc source-validation control: a single logit residual scale per checkpoint."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from c2_baselines import LOADS, read
from self_experiment import build, metrics, set_seed
from ticformer.event_prior import EventResidual, event_prior

# Fine V21 calibration: the original five-point grid was a separate run.
GRID = tuple(i / 20 for i in range(21))


@torch.inference_mode()
def parts(net,x,batch):
    net.eval()
    order = torch.randperm(len(x),generator=torch.Generator().manual_seed(1701))
    residual=torch.empty(len(x),8)
    prior=torch.empty_like(residual)
    for idx in order.split(batch):
        residual[idx]=net.net(x[idx])["logits"]
        prior[idx]=event_prior(x[idx])
    if not torch.isfinite(prior+residual).all():
        raise ValueError("Nonfinite logits")
    return prior,residual


def predict(z):
    return z[:,:2].softmax(1)[:,1].numpy(),z[:,2:].argmax(1).numpy()+1


def select(y,prior,residual):
    scores=[metrics(y,*predict(prior+alpha*residual))["e2e_mf1"] for alpha in GRID]
    return GRID[int(np.argmax(scores))], scores


def run(root,out,folder,methods):
    jobs=[]
    for method in methods:
        for seed in (42,43,44):
            for fold in (LOADS if folder!="c1_v21" else ("all",)):
                src=root/folder/method/str(seed)/fold
                config=json.loads((src/"config.json").read_text())
                if (config["method"],config["seed"],config["held"])!=(method,seed,fold):
                    raise ValueError("Wrong config")
                jobs.append((config,src,out/folder/method/str(seed)/fold))
    for part in ("val","test"):
        for cfg,src,dst in jobs:
            a=SimpleNamespace(**cfg)
            a.input=a.recipe
            a.data=Path(a.data)
            a.device="cpu"
            set_seed(a.seed)
            net=EventResidual(build(a))
            net.load_state_dict(torch.load(src/"best.pth",weights_only=True,map_location="cpu"))
            x,y,d=read(a,a.held,part)
            prior,residual=parts(net,x,a.batch)
            if part=="val":
                alpha,scores=select(y.numpy(),prior,residual)
                dst.mkdir(parents=True,exist_ok=False)
                (dst/"selection.json").write_text(json.dumps(dict(grid=GRID,validation=scores,alpha=alpha)))
                np.savez_compressed(dst/"val.npz",prior=prior.numpy(),residual=residual.numpy())
                continue
            with np.load(src/"predictions.npz") as old:
                prob,kind=predict(prior+residual)
                np.testing.assert_allclose(prob,old["alarm_prob"],rtol=0,atol=1e-6)
                np.testing.assert_array_equal(kind,old["type_pred"])
            np.savez_compressed(dst/"test.npz",prior=prior.numpy(),residual=residual.numpy(),
                                y=y.numpy(),domain=d.numpy())
        print(folder,part,len(jobs),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    root=Path("local_runs")
    out=root/"v21_scale"
    out.mkdir(exist_ok=False)
    run(root,out,"c1_v21",("tic","timesnet"))
    for folder in ("c2_v21","c2_v21_time"):
        run(root,out,folder,("tic","coral"))
