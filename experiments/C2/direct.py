"""Train TIC-Former C2 Direct, or verify its checkpoints on prepared partitions."""
import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from model.TIC_Former import TIC_Former
from report import score
from ticformer.metrics import f1_score
from utils.cond_supcon_strong import StrengthenedSupConLoss
from utils.losses import minimax_kl_loss

LOADS = ("bg2M", "bg10M", "bg20M", "bg35M")
SEEDS = (42, 43, 44)
ARMS = ("direct", "swap")


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def save(file, obj):
    with file.open("x", encoding="utf-8") as fp:
        json.dump(obj, fp, indent=2, allow_nan=False)


def source_metrics(item):
    c = item["counts"]
    if len(c)!=7 or any(len(row)!=7 or sum(row)==0 or any(type(x)!=int or x<0 for x in row) for row in c):
        raise ValueError("Invalid count matrix")
    scores = dict(e2e_mf1=score(c),far=sum(c[0][1:])/sum(c[0]),
                  fnr=sum(r[0] for r in c[1:])/sum(map(sum,c[1:])))
    if any(abs(item[k]-v)>1e-9 for k,v in scores.items()):
        raise ValueError("Metric mismatch")
    return scores


def source_grid(rows):
    grid={}
    within={}
    support={}
    for r in rows:
        h,d,s,a=r["held"],r["third"],r["seed"],r["arm"]
        key=h,d,s,a
        pair="".join(str(i) for i in range(4) if i not in (h,d))
        if r["pair"]!=pair or key in grid or not 1<=r["epoch"]<=18:
            raise ValueError("Wrong source assignment, repeated direction or invalid epoch")
        info=(r["epoch"],r["within"]["counts"])
        if within.setdefault((pair,s,a),info)!=info:
            raise ValueError("The same fitted pair must serve both transfer directions")
        for k,part in (("within",pair),("transfer",str(d))):
            values=source_metrics(r[k])
            n=list(map(sum,r[k]["counts"]))
            if support.setdefault(part,n)!=n:
                raise ValueError("Class support changed")
            if k=="transfer":
                grid[key]=values
    expected={(h,d,s,a) for h,d,s,a in product(range(4),range(4),SEEDS,ARMS) if h!=d}
    if set(grid)!=expected:
        raise ValueError("Incomplete inner screen")
    for i,j in combinations(range(4),2):
        if support[f"{i}{j}"]!=[x+y for x,y in zip(support[str(i)],support[str(j)])]:
            raise ValueError("Inconsistent within and transfer support")
    return grid


def summary(grid,h):
    means={}
    seeds={}
    for a in ARMS:
        rows=[grid[h,d,s,a] for d in range(4) if d!=h for s in SEEDS]
        means[a]={k:mean(v[k] for v in rows) for k in ("e2e_mf1","far","fnr")}
        seeds[a]=[mean(grid[h,d,s,a]["e2e_mf1"] for d in range(4) if d!=h) for s in SEEDS]
    p,q=means["direct"],means["swap"]
    wins=sum(b>a for a,b in zip(seeds["direct"],seeds["swap"]))
    advance=(q["e2e_mf1"]>p["e2e_mf1"] and wins>=2 and q["far"]<p["far"]
             and q["fnr"]-p["fnr"]<=.01+1e-12)
    return means,wins,advance


def read(root, fold, part):
    path = root / "v21_time" / "C2" / fold
    meta = load(path / "metadata.json")
    if (meta.get("recipe") != "events-v21" or meta["held"] != fold
            or meta["sources"] != [k for k in LOADS if k != fold]):
        raise ValueError(f"Unexpected split: {path}")
    with np.load(path / (part + ".npz"), allow_pickle=False) as z:
        x, y, d = z["x"], z["y"], z["d"]
    held = {LOADS.index(fold)}
    expect = held if part == "test" else set(range(4)) - held
    if (y.ndim != 1 or d.shape != y.shape or set(d) != expect or set(y) != set(range(7))
            or x.shape != (len(y), 10, 36) or not np.isfinite(x).all()):
        raise ValueError(f"Invalid {part} partition: {path}")
    return torch.from_numpy(x), torch.LongTensor(y), torch.LongTensor(d)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def swap_type(x):
    if x.shape[1:]!=(10,36):
        raise ValueError("Expected event blocks")
    return torch.cat([x[:,:,:6],x[:,:,6:].roll(1,0)],2)


def alarm_aux(net,x,labels,weight):
    # Keep the normal forward pass and the next shuffle on the control RNG stream.
    with torch.random.fork_rng(devices=[]):
        z = net(swap_type(x),labels)["logits"][:,:2]
        return .5*F.cross_entropy(z,(labels>0).long(),weight=z.new_tensor([weight,1.]))


def losses(logits,y,clean_weight=1.):
    jam=y>0
    alarm=F.cross_entropy(logits[:,:2],jam.long(),reduction="none")
    if clean_weight!=1.:
        weights=torch.where(jam,1.,clean_weight)
        alarm=alarm*weights/weights.mean()
    kinds=F.cross_entropy(logits[:,2:],y-1,ignore_index=-1,reduction="none")
    return alarm+kinds*len(y)/jam.sum().clamp_min(1)


@torch.inference_mode()
def evaluate(net, part):
    net.eval()
    x, labels, _ = part
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(1701))
    z = torch.empty(len(x), 8)
    for idx in order.split(128):
        z[idx] = net(x[idx])["logits"]
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite outputs")
    y = labels.numpy()
    alarm = (z[:, :2].softmax(1)[:, 1] >= .5).numpy().astype(int)
    kind = z[:, 2:].argmax(1).numpy() + 1
    pred = alarm * kind
    jam = y > 0
    cm = np.bincount(y * 7 + pred, minlength=49).reshape(7, 7)
    stats = dict(alarm_f1=f1_score(jam.astype(int), alarm),
                 far=float(alarm[~jam].mean()), fnr=float((alarm[jam] == 0).mean()),
                 type_mf1=f1_score(y[jam], kind[jam], labels=range(1, 7), average="macro"),
                 e2e_mf1=f1_score(y, pred, labels=range(7), average="macro"),
                 e2e_acc=float((y == pred).mean()))
    return stats, cm.tolist()


def train(net, source, val, out, swap):
    x, y, d = source
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 18, eta_min=.0002)
    contrast = StrengthenedSupConLoss(temperature=.07, ignore_index=-1, beta=3)
    best, history = -1, []
    for ep in range(18):
        net.train()
        net.set_grl(ep >= 3, .1 * min(ep / 10, 1))
        ids = torch.arange(ep % 10, len(x), 10)
        for ix in ids[torch.randperm(len(ids))].split(128):
            opt.zero_grad(set_to_none=True)
            res = net(x[ix], y[ix])
            ce = losses(res["logits"], y[ix], 4.)
            loss = ce.mean() + .05 * contrast(res["proj_feat"], y[ix], d[ix]) + res["loss_gate"]
            if ep >= 3:
                loss = loss + F.cross_entropy(res["logits_bg"], d[ix])
            if ep >= 5:
                loss = loss + .2 * ep / 18 * torch.stack([
                    minimax_kl_loss(p, s.detach()).mean()
                    for p, s in zip(res["prior"], res["series"])]).mean()
            if swap:
                loss = loss + alarm_aux(net, x[ix], y[ix], 4.)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
        sched.step()
        stats, _ = evaluate(net, val)
        history.append(stats)
        if stats["e2e_mf1"] > best:
            best, epoch = stats["e2e_mf1"], ep + 1
            torch.save(net.state_dict(), out / "best.pth")
        elif ep + 1 - epoch >= 6:
            break
    save(out / "validation.json", dict(best_epoch=epoch, history=history))


def run(job):
    data, folder, fold, seed, phase, swap, use_csa = job
    torch.set_num_threads(2)
    set_seed(seed)
    net = TIC_Former.for_protocol("C2-direct", use_csa=use_csa)
    out = folder / fold / "tic" / str(seed)
    val = read(data, fold, "val")
    if phase == "train":
        out.mkdir(parents=True, exist_ok=False)
        train(net, read(data, fold, "train"), val, out, swap)
    record = load(out / "validation.json")
    history = [v["e2e_mf1"] for v in record["history"]]
    epoch = int(np.argmax(history)) + 1
    if epoch != record["best_epoch"]:
        raise ValueError(f"Invalid checkpoint selection: {out}")
    net.load_state_dict(torch.load(out / "best.pth", map_location="cpu", weights_only=True))
    stats, _ = evaluate(net, val)
    np.testing.assert_allclose(stats["e2e_mf1"], history[epoch - 1], atol=1e-9, rtol=0)
    row = dict(method="tic", seed=seed, epoch=epoch, val=stats["e2e_mf1"], fold=fold)
    if use_csa:
        row["use_csa"] = True
    if swap:
        row["alarm_aux"] = "swap_type"
    if phase == "train":
        save(out / "selection.json", row)
    else:
        if row != load(out / "selection.json"):
            raise ValueError(f"Selection changed: {out}")
        row["test"], row["counts"] = evaluate(net, read(data, fold, "test"))
        if phase == "verify":
            if row != load(out / "test.json"):
                raise ValueError(f"Replay mismatch: {out}")
        else:
            save(out / "test.json", row)
    print(phase, fold, seed, round(row.get("test", stats)["e2e_mf1"], 6), flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("local_data"),
                   help="Directory containing v21_time/C2/<fold>/{train,val,test}.npz and metadata.json")
    p.add_argument("--out", type=Path, required=True, help="New output folder, or existing run for --verify")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--csa", action="store_true", help="Enable cross-stream attention for C2 Direct")
    p.add_argument("--verify", action="store_true", help="Replay trusted local checkpoints without writing")
    p.add_argument("--source-screen", type=Path, help="Optional source-only inner validation source.json")
    p.add_argument("--direct-root", type=Path, help="Direct checkpoints reused by a split screened archive")
    args = p.parse_args()
    if args.workers < 1 or (args.direct_root and not (args.verify and args.source_screen)):
        p.error("Require positive workers; --direct-root requires --verify and --source-screen")
    config = args.out / "model.json"
    if args.verify:
        # Older Direct checkpoints predate the optional attention branch.
        use_csa = load(config)["use_csa"] if config.exists() else False
        if not isinstance(use_csa, bool) or (args.csa and not use_csa):
            p.error("The requested CSA configuration does not match this checkpoint directory")
    else:
        use_csa = args.csa
    if use_csa and args.source_screen:
        p.error("The legacy source screen was fitted without CSA")
    approved = {f: False for f in LOADS}
    if args.source_screen:
        grid = source_grid(load(args.source_screen))
        approved = {f: summary(grid, i)[2] for i, f in enumerate(LOADS)}
    for fold in LOADS:
        path = args.data / "v21_time" / "C2" / fold
        files = ["metadata.json", "val.npz", "test.npz"]
        if not args.verify:
            files.append("train.npz")
        for name in files:
            if not (path / name).is_file():
                p.error(f"Missing partition file: {path / name}")
    if args.verify:
        if args.source_screen and load(args.out / "screen.json") != approved:
            p.error("Source screening decisions changed")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        save(config, {"protocol": "C2-direct", "use_csa": use_csa})
        if args.source_screen:
            save(args.out / "screen.json", approved)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for phase in (["verify"] if args.verify else ["train", "test"]):
            jobs = []
            for fold in LOADS:
                folder = args.direct_root if args.direct_root and not approved[fold] else args.out
                jobs.extend((args.data, folder, fold, seed, phase, approved[fold], use_csa) for seed in SEEDS)
            rows = list(pool.map(run, jobs))
            if args.verify:
                if rows != load(args.out / "test.json"):
                    raise ValueError("Inconsistent aggregate")
            else:
                save(args.out / (phase + ".json"), rows)
    scores = [mean(r["test"]["e2e_mf1"] for r in rows if r["seed"] == s) for s in SEEDS]
    name = "direct + CSA" if use_csa else ("screened" if args.source_screen else "direct")
    print("TIC-Former C2", name,
          f"E2E Macro-F1 {mean(scores):.6f} (SD {stdev(scores):.6f})")


if __name__ == "__main__":
    main()
