import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from ticformer.structural import StructuralTIC
from ticformer.alarm_order import loss as order_loss
from ticformer.episode import episode as episode_loss
from ticformer.event_prior import event_prior
from ticformer.metrics import f1_score, confusion_matrix
from c2_fusion import LOADS, KEYS, configs, event_scores, infer, load, main_data, score_bank
from c2_history import read as read_hist
import tic_former_c2_gate as gate


def load_v21(folder, part):
    with np.load(folder / f"{part}.npz", allow_pickle=False) as z:
        return z["x"].astype(np.float32), z["y"].astype(np.int64), z["d"].astype(np.int64), z["lengths"].astype(np.int64)


def replay_v22_seed(a, fold, part, seed):
    domains = [fold] if part == "test" else [k for k in LOADS if k != fold]
    n = []
    x, y, d = load(a.events, domains, part, KEYS, n)
    features, yo, do, no = main_data(a, domains, part)
    for u, v in ((y, yo), (d, do), (n, no)):
        np.testing.assert_array_equal(u, v)
    if part == "val":
        old, yo, do, no = read_hist(a, domains, part)
        for u, v in ((y, yo), (d, do), (n, no)):
            np.testing.assert_array_equal(u, v)
        features.update(old)
    sub = Path(str(seed)) / fold
    raw = score_bank(features, a.base / sub, a.models / sub)
    extra = event_scores(x, a.runs / sub)
    g, v = infer(raw, extra, n, *configs(a, sub), "rare")["fusion"]
    return g.astype(np.float64), v.astype(np.float64), np.asarray(n), y, d


def track2_c1(x, n, y, d):
    with torch.inference_mode():
        p = event_prior(torch.from_numpy(x))
    gap = (p[:, 1] - p[:, 0]).numpy().astype(np.float64)
    prob = p[:, 2:].softmax(1).numpy().astype(np.float64)
    return gap, prob, n, y, d


def losses(logits, y, clean_weight=1.0):
    jam = y > 0
    alarm = F.cross_entropy(logits[:, :2], jam.long(), reduction="none")
    if clean_weight != 1.0:
        weights = torch.where(jam, 1.0, clean_weight)
        alarm = alarm * weights / weights.mean()
    kinds = F.cross_entropy(logits[:, 2:], y - 1, ignore_index=-1, reduction="none")
    return alarm + kinds * len(y) / jam.sum().clamp_min(1)


def score_preds(y, alarm, kind):
    pred = alarm.astype(int) * kind
    jam = y > 0
    cm = confusion_matrix(y, pred, labels=list(range(7)))
    tn, fp, fn, tp = confusion_matrix(jam.astype(int), alarm.astype(int), labels=[0, 1]).ravel()
    return dict(
        alarm_f1=f1_score(jam.astype(int), alarm.astype(int), zero_division=0),
        far=float(fp / max(1, fp + tn)),
        fnr=float(fn / max(1, fn + tp)),
        type_mf1=f1_score(y[jam], kind[jam], labels=list(range(1, 7)), average="macro", zero_division=0),
        e2e_mf1=f1_score(y, pred, labels=list(range(7)), average="macro", zero_division=0),
        confusion=cm.tolist(),
    )


def train_track1(folder, seed, a):
    device = torch.device("cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_tr, y_tr, d_tr, _ = load_v21(folder, "train")
    x_va, y_va, d_va, n_va = load_v21(folder, "val")
    x_te, y_te, d_te, n_te = load_v21(folder, "test")

    tx, ty, td = torch.from_numpy(x_tr).to(device), torch.from_numpy(y_tr).to(device), torch.from_numpy(d_tr).to(device)
    vx = torch.from_numpy(x_va).to(device)
    ex = torch.from_numpy(x_te).to(device)

    width = a.width if a.width is not None else 72
    net = StructuralTIC(
        "full", (6, 15, 15), width=width, stage_aware=True, classes=8,
        strict_pairs=True, association_reduction="sum"
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=a.lr * 0.1)

    best, bad, best_state = -1.0, 0, None
    n = len(ty)
    for ep in range(a.epochs):
        net.train()
        ids = torch.arange(ep % a.step, n, a.step, device=device)
        ids = ids[torch.randperm(len(ids), device=device)]
        for idx in ids.split(a.batch):
            opt.zero_grad(set_to_none=True)
            res = net(tx[idx])
            ce = losses(res["logits"], ty[idx], a.clean_weight)
            loss = net.objective(res, ce, td[idx], ty[idx], ep)
            if a.order_w > 0:
                ol, _, _ = order_loss(res["logits"], ty[idx], td[idx])
                loss = loss + a.order_w * ol
            if a.ep_w > 0:
                el, _ = episode_loss(res["features"], ty[idx], td[idx])
                loss = loss + a.ep_w * el
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.inference_mode():
            lv = torch.cat([net(vx[i])["logits"].cpu() for i in torch.arange(len(vx), device=device).split(512)])
            sc = score_preds(y_va, (lv[:, 1] >= lv[:, 0]).numpy(), lv[:, 2:].argmax(1).numpy() + 1)["e2e_mf1"]
        if sc > best:
            best, bad = sc, 0
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break

    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net.eval()
    with torch.inference_mode():
        lv = torch.cat([net(vx[i])["logits"].cpu() for i in torch.arange(len(vx), device=device).split(512)])
        le = torch.cat([net(ex[i])["logits"].cpu() for i in torch.arange(len(ex), device=device).split(512)])
    return dict(
        gap_va=(lv[:, 1] - lv[:, 0]).numpy(),
        gap_te=(le[:, 1] - le[:, 0]).numpy(),
        prob_va=lv[:, 2:].softmax(1).numpy(),
        prob_te=le[:, 2:].softmax(1).numpy(),
        x_va=x_va, y_va=y_va, d_va=d_va, n_va=n_va,
        x_te=x_te, y_te=y_te, d_te=d_te, n_te=n_te,
    )


def eval_dual(protocol, t1_list, t2_va_list, t2_te_list):
    y_va, d_va, n_va = t1_list[0]["y_va"], t1_list[0]["d_va"], t1_list[0]["n_va"]
    y_te, n_te = t1_list[0]["y_te"], t1_list[0]["n_te"]

    t1_g_va = np.mean([np.tanh(x["gap_va"] / 3.0) for x in t1_list], axis=0)
    t1_g_te = np.mean([np.tanh(x["gap_te"] / 3.0) for x in t1_list], axis=0)
    t1_p_va = np.mean([x["prob_va"] for x in t1_list], axis=0)
    t1_p_te = np.mean([x["prob_te"] for x in t1_list], axis=0)

    t2_g_va = np.stack([x[0] for x in t2_va_list])
    t2_g_te = np.stack([x[0] for x in t2_te_list])
    t2_p_va = np.mean([x[1] for x in t2_va_list], axis=0)
    t2_p_te = np.mean([x[1] for x in t2_te_list], axis=0)

    if protocol == "C1":
        best_val, best_cfg = -1.0, (0.5, 0.5, 0.0)
        for w_a in (0.1, 0.25, 0.5, 0.75, 0.9):
            g_va = w_a * t1_g_va + (1.0 - w_a) * np.tanh(t2_g_va.mean(0) / 3.0)
            for w_t in (0.1, 0.25, 0.5, 0.75, 0.9):
                kind_va = (w_t * t1_p_va + (1.0 - w_t) * t2_p_va).argmax(1) + 1
                sc = score_preds(y_va, g_va >= 0, kind_va)["e2e_mf1"]
                if sc > best_val:
                    best_val, best_cfg = sc, (w_a, w_t, 0.0)
        w_a, w_t, sc_u = best_cfg
        g_te = w_a * t1_g_te + (1.0 - w_a) * np.tanh(t2_g_te.mean(0) / 3.0)
        al_te = g_te >= 0
        kind_te = (w_t * t1_p_te + (1.0 - w_t) * t2_p_te).argmax(1) + 1
    else:
        best_cost, best_wa, sc_u = 1e9, 0.01, 0.5
        for w_a in (0.01, 0.02, 0.05):
            g_va = w_a * t1_g_va[None, :] + (1.0 - w_a) * t2_g_va
            cand_sc, tests = gate.calibrate(g_va, n_va, y_va, d_va)
            cost = min(t["cost"] for t in tests if t["eligible"])
            if cost < best_cost:
                best_cost, best_wa, sc_u = cost, w_a, cand_sc
        jam_va = y_va > 0
        best_wt, best_tv = 0.01, -1.0
        for w_t in (0.01, 0.02, 0.05):
            kind_va = (w_t * t1_p_va + (1.0 - w_t) * t2_p_va).argmax(1) + 1
            tv = f1_score(y_va[jam_va], kind_va[jam_va], labels=list(range(1, 7)), average="macro", zero_division=0)
            if tv > best_tv:
                best_tv, best_wt = tv, w_t
        w_a, w_t = best_wa, best_wt
        g_te = w_a * t1_g_te[None, :] + (1.0 - w_a) * t2_g_te
        al_te = gate.combined(g_te, n_te, sc_u)
        kind_te = (w_t * t1_p_te + (1.0 - w_t) * t2_p_te).argmax(1) + 1

    res = score_preds(y_te, al_te, kind_te)
    res["cfg"] = f"wa={w_a},wt={w_t},sc={sc_u}"
    return res


def load_public(folder, part, protocol, fold):
    x = np.load(folder / f"{part}_data/{part}_X.npy", allow_pickle=False).astype(np.float32)
    y = np.load(folder / f"{part}_data/{part}_y.npy", allow_pickle=False).astype(np.int64)
    d = np.zeros_like(y)
    if part == "train" and protocol in ("B1", "B2") and (folder / "train_data/train_z.npy").is_file():
        meta = np.load(folder / "train_data/train_z.npy", allow_pickle=False)
        vals = meta[:, 3 if protocol == "B1" else 2].astype(str)
        _, ids = np.unique(vals, return_inverse=True)
        d = ids.astype(np.int64)
    return x, y, d


def train_public_fold(folder, protocol, fold, seed, a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_tr, y_tr, d_tr = load_public(folder, "train", protocol, fold)
    x_va, y_va, _ = load_public(folder, "val", protocol, fold)
    x_te, y_te, _ = load_public(folder, "test", protocol, fold)

    tx, ty, td = torch.from_numpy(x_tr).to(device), torch.from_numpy(y_tr).to(device), torch.from_numpy(d_tr).to(device)
    vx = torch.from_numpy(x_va).to(device)
    ex = torch.from_numpy(x_te).to(device)

    domains = max(1, int(d_tr.max()) + 1)
    width = a.width if a.width is not None else 148
    net = StructuralTIC(
        "no_mask", (37,), width=width, stage_aware=False, classes=2,
        strict_pairs=False, association_reduction="sum"
    ).to(device)
    if net.domain is not None and domains != 4:
        in_dim = net.domain.in_features
        net.domain = torch.nn.Linear(in_dim, domains).to(device)

    opt = torch.optim.AdamW(net.parameters(), lr=a.pub_lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.pub_epochs, eta_min=a.pub_lr * 0.1)
    avg = "macro" if protocol == "B2" else "binary"

    best, bad, best_state = -1.0, 0, None
    t0 = time.time()
    n = len(ty)
    for ep in range(a.pub_epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        for idx in perm.split(a.batch):
            opt.zero_grad(set_to_none=True)
            res = net(tx[idx])
            ce = F.cross_entropy(res["logits"], ty[idx], reduction="none")
            if domains > 1 and a.pub_dg:
                loss = net.objective(res, ce, td[idx], ty[idx], ep)
            else:
                terms = net.terms(res, ty[idx], td[idx], 0.0)
                loss = ce.mean() + 0.2 * terms.get("association", 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.inference_mode():
            lv = torch.cat([net(vx[i])["logits"].cpu() for i in torch.arange(len(vx), device=device).split(512)])
            pv = (lv.softmax(-1)[:, 1] >= 0.5).numpy().astype(int)
            sc = f1_score(y_va, pv, average=avg, zero_division=0)
        if sc > best:
            best, bad = sc, 0
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.pub_patience:
                break

    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net.eval()
    with torch.inference_mode():
        le = torch.cat([net(ex[i])["logits"].cpu() for i in torch.arange(len(ex), device=device).split(512)])
        pe = (le.softmax(-1)[:, 1] >= 0.5).numpy().astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pe, labels=[0, 1]).ravel()
    cm = confusion_matrix(y_te, pe, labels=[0, 1]).tolist()
    score_val = f1_score(y_te, pe, average=avg, zero_division=0)
    return dict(
        score=float(score_val),
        far=float(fp / max(1, fp + tn)),
        fnr=float(fn / max(1, fn + tp)),
        confusion=cm,
        secs=time.time() - t0,
    )


def run_public(protocol, a):
    folds = ["all"] if protocol == "A" else (
        ["10db", "20db", "25db", "additional_end_devices", "dynamic_gain", "los", "nlos"] if protocol == "B1"
        else ["constant", "random", "reactive"]
    )
    base_dir = Path(a.public_data) / protocol
    out_dir = Path(a.out) / protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, seed_means = [], []
    for s in a.seeds:
        vals = []
        for f in folds:
            folder = base_dir if f == "all" else base_dir / f"fold_{f}"
            res = train_public_fold(folder, protocol, f, s, a)
            vals.append(res["score"])
            rows.append(dict(
                protocol=protocol, seed=s, fold=f, track2=False,
                score=res["score"], far=res["far"], fnr=res["fnr"],
                confusion=json.dumps(res["confusion"]),
            ))
            print(f"[{protocol}] {f:22s} s={s} (track2=off) | score={res['score']:.4f} far={res['far']:.4f} fnr={res['fnr']:.4f} ({res['secs']:.1f}s)", flush=True)
        seed_means.append(float(np.mean(vals)))
        print(f"==> [{protocol}] seed={s} mean={seed_means[-1]:.6f}", flush=True)
    with (out_dir / "folds.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"==> [{protocol}] 3-SEED MEAN: {np.mean(seed_means):.6f} ± {np.std(seed_means, ddof=1):.6f}", flush=True)


def run_protocol(protocol, a):
    if protocol in ("A", "B1", "B2"):
        return run_public(protocol, a)
    folds = ["all"] if protocol == "C1" else ["bg2M", "bg10M", "bg20M", "bg35M"]
    data_root = Path("local_data/v21_c1/C1") if protocol == "C1" else Path("local_data/v21_time/C2")
    gp = None if protocol == "C1" else gate.paths(Path(a.v22_root), Path("local_data"))

    out_dir = Path(a.out) / protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    all_t1 = {f: [] for f in folds}
    all_t2_va = {f: [] for f in folds}
    all_t2_te = {f: [] for f in folds}
    seed_rows, seed_means = [], []

    for s in a.seeds:
        rows = []
        for f in folds:
            t0 = time.time()
            t1 = train_track1(data_root / f, s, a)
            if protocol == "C1":
                t2_va = track2_c1(t1["x_va"], t1["n_va"], t1["y_va"], t1["d_va"])
                t2_te = track2_c1(t1["x_te"], t1["n_te"], t1["y_te"], t1["d_te"])
            else:
                t2_va = replay_v22_seed(gp, f, "val", s)
                t2_te = replay_v22_seed(gp, f, "test", s)
            all_t1[f].append(t1)
            all_t2_va[f].append(t2_va)
            all_t2_te[f].append(t2_te)
            res = eval_dual(protocol, [t1], [t2_va], [t2_te])
            rows.append(res)
            seed_rows.append(dict(
                protocol=protocol, seed=s, fold=f, cfg=res["cfg"],
                alarm_f1=res["alarm_f1"], far=res["far"], fnr=res["fnr"],
                type_mf1=res["type_mf1"], e2e_mf1=res["e2e_mf1"],
                confusion=json.dumps(res["confusion"]),
            ))
            print(f"[{protocol}] {f:6s} s={s} ({res['cfg']}) | alarm={res['alarm_f1']:.4f} far={res['far']:.4f} type={res['type_mf1']:.4f} e2e={res['e2e_mf1']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        m = {k: float(np.mean([r[k] for r in rows])) for k in ("alarm_f1", "far", "type_mf1", "e2e_mf1")}
        seed_means.append(m["e2e_mf1"])
        print(f"==> [{protocol}] seed={s} mean: alarm={m['alarm_f1']:.4f} far={m['far']:.4f} type={m['type_mf1']:.4f} e2e={m['e2e_mf1']:.4f}", flush=True)

    with (out_dir / "folds.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(seed_rows[0].keys()))
        w.writeheader(); w.writerows(seed_rows)

    ens_rows = []
    for f in folds:
        res = eval_dual(protocol, all_t1[f], all_t2_va[f], all_t2_te[f])
        ens_rows.append(dict(
            protocol=protocol, group=1, fold=f, cfg=res["cfg"],
            alarm_f1=res["alarm_f1"], far=res["far"], fnr=res["fnr"],
            type_mf1=res["type_mf1"], e2e_mf1=res["e2e_mf1"],
            confusion=json.dumps(res["confusion"]),
        ))
        print(f"[{protocol}] {f:6s} ENS ({res['cfg']}) | alarm={res['alarm_f1']:.4f} far={res['far']:.4f} type={res['type_mf1']:.4f} e2e={res['e2e_mf1']:.4f}", flush=True)

    em = {k: float(np.mean([r[k] for r in ens_rows])) for k in ("alarm_f1", "far", "type_mf1", "e2e_mf1")}
    print(f"==> [{protocol}] 3-SEED INDIV E2E_MF1: {np.mean(seed_means):.6f} ± {np.std(seed_means, ddof=1):.6f}", flush=True)
    print(f"==> [{protocol}] 3-SEED ENSEMBLE: alarm={em['alarm_f1']:.6f} far={em['far']:.6f} type={em['type_mf1']:.6f} e2e={em['e2e_mf1']:.6f}", flush=True)
    with (out_dir / "ensemble_folds.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(ens_rows[0].keys()))
        w.writeheader(); w.writerows(ens_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--protocols", nargs="+", choices=["A", "B1", "B2", "C1", "C2"], default=["C1", "C2"])
    p.add_argument("--public-data", default="../B/local_data")
    p.add_argument("--pub-epochs", type=int, default=15)
    p.add_argument("--pub-patience", type=int, default=6)
    p.add_argument("--pub-lr", type=float, default=1e-3)
    p.add_argument("--pub-dg", action="store_true", default=True)
    p.add_argument("--no-track2", action="store_true", help="Disable auxiliary statistical inference")
    p.add_argument("--v22-root", default="fit/c2_v22_base")
    p.add_argument("--out", default="runs_dual_unified")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--clean-weight", type=float, default=2.0)
    p.add_argument("--order-w", type=float, default=1.0)
    p.add_argument("--ep-w", type=float, default=0.5)
    a = p.parse_args()
    for proto in a.protocols:
        run_protocol(proto, a)
