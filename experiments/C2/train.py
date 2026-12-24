"""Train the context-conditioned TIC-Former on prepared C2 partitions."""
import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from model.TIC_Former import TIC_Former
from utils.cond_supcon_strong import StrengthenedSupConLoss
from utils.losses import minimax_kl_loss

FOLDS = ("bg2M", "bg10M", "bg20M", "bg35M")
ORDER = [1,2,5,6,7,8,24,25,26,29,30,31,3,4,*range(9,19),27,28,32,33,34,35,19,20,21,22,23,36]


def data(root, fold, split):
    folder = root / "C2" / ("fold_" + fold) / (split + "_data")
    def read(key):
        return np.load(folder / (split + "_" + key + ".npy"), allow_pickle=False)
    y, d = read("y"), read("y_bg")
    held = FOLDS.index(fold)
    if set(d) != ({held} if split == "test" else set(range(4)) - {held}):
        raise ValueError("Unexpected domains")
    with np.load(root / "v21_time" / "C2" / fold / (split + ".npz")) as z:
        np.testing.assert_array_equal(z["y"], y)
        np.testing.assert_array_equal(z["d"], d)
        x = np.concatenate((np.arcsinh(read("X")[:, :, ORDER]), z["x"]), axis=2)
    if not np.isfinite(x).all() or x.shape != (len(y),10,72):
        raise ValueError("Invalid aligned features")
    return torch.FloatTensor(x), torch.LongTensor(y), torch.LongTensor(d)


@torch.inference_mode()
def evaluate(net, split):
    net.eval()
    x, y, _ = split
    logits = torch.cat([net(batch)["logits"] for batch in x.split(256)])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    alarm = logits[:, :2].softmax(1)[:, 1] >= .5
    pred = alarm.long() * (logits[:, 2:].argmax(1) + 1)
    cm = torch.bincount(7*y + pred, minlength=49).reshape(7,7)
    f1 = 2*cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return f1.mean().item(), cm.tolist()


def fit(job):
    root, folder, fold, seed = job
    out = folder / fold / str(seed)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x,y,d = data(root, fold, "train")
    val = data(root, fold, "val")
    net = TIC_Former.for_protocol("C2")
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 18, eta_min=.0002)
    contrast = StrengthenedSupConLoss(temperature=.07, ignore_index=-1, beta=3)
    history = []
    best = -1
    for epoch in range(18):
        net.train()
        net.set_grl(epoch >= 3, .1 * min(epoch/10, 1))
        ids = torch.arange(epoch % 10, len(x), 10)
        for ix in ids[torch.randperm(len(ids))].split(128):
            opt.zero_grad(set_to_none=True)
            labels = y[ix]
            r = net(x[ix], labels)
            z = r["logits"]
            alarm = F.cross_entropy(z[:, :2], (labels>0).long(), weight=z.new_tensor([4.,1.]))
            kind = F.cross_entropy(z[:, 2:], labels-1, ignore_index=-1, reduction="sum")
            loss = alarm + kind/(labels>0).sum().clamp_min(1) + r["loss_gate"]
            loss = loss + .05*contrast(r["proj_feat"], labels, d[ix])
            if epoch >= 3:
                loss = loss + F.cross_entropy(r["logits_bg"], d[ix])
            if epoch >= 5:
                loss = loss + .2*epoch/18*torch.stack([minimax_kl_loss(p,s.detach()).mean()
                    for p,s in zip(r["prior"], r["series"])]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
        sched.step()
        score, _ = evaluate(net, val)
        history.append(score)
        if score > best:
            best, chosen = score, epoch
            torch.save(net.state_dict(), out/"best.pth")
        elif epoch-chosen >= 6:
            break
    record = dict(fold=fold, seed=seed, history=history, best_epoch=chosen+1, best=best)
    (out/"validation.json").write_text(json.dumps(record))
    print(fold, seed, "validation", round(best, 6), flush=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    jobs = [(a.data,a.out,fold,s) for fold in FOLDS for s in (42,43,44)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        runs = list(pool.map(fit, jobs))
    (a.out/"validation.json").write_text(json.dumps(runs, indent=2))
    print("Source validation:", np.mean([r["best"] for r in runs]))


if __name__ == "__main__":
    main()
