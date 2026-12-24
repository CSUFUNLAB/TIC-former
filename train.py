"""Raw-data training and evaluation. Archive scores never enter training."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import json
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from prepare import tracks, prepare, FOLDS, digest
from experiments.common.model.TIC_Former import TIC_Former
from verify import (
    verify,
    require,
    recount,
    write_rows,
    matrix,
    f1,
    measure,
    SEEDS,
    THRESHOLD,
    digest_array,
)

ROOT = Path(__file__).resolve().parent
# New fixed choices within published ranges, NOT recovered author selections.
BASE_CFG = dict(
    width=128,
    heads=4,
    layers=2,
    ff=256,
    dropout=0.10,
    lr=0.0002,
    wd=0.001,
    epochs=60,
    patience=10,
    batch=64,
    beta=1.0,
    temperature=0.07,
    aux=0.2,
    grl=0.1,
    con=0.05,
    bg=1.0,
)
CONFIG = {
    p: dict(BASE_CFG, protocol=p, threshold=THRESHOLD, load_labels=p.startswith("C")) for p in FOLDS
}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch.Generator().manual_seed(seed)


def software(device):
    return dict(
        python=sys.version,
        numpy=np.__version__,
        torch=str(torch.__version__),
        platform=platform.platform(),
        device=device,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        threads=torch.get_num_threads(),
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )


def subset(data):
    x, y, d, ids = data
    idx = np.concatenate(
        [
            np.flatnonzero((y == i) & (d == j))[:2]
            for i, j in np.unique(np.column_stack((y, d)), axis=0)
        ]
    )
    return tuple(a[idx] for a in data)


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    alarms, types = [], []
    for chunk in torch.from_numpy(x).split(128):
        a, t, _, _ = model(chunk.to(device))
        alarms.append(a.softmax(1)[:, 1].cpu())
        types.append(t.argmax(1).cpu())
    return torch.cat(alarms).numpy(), torch.cat(types).numpy()


def fit(model, arrays, gen, run, device, workers):
    cfg = model.cfg
    x, y, d, _ = arrays["train"]
    compact_d = np.searchsorted(np.unique(d), d)
    loader = DataLoader(
        TensorDataset(*map(torch.from_numpy, (x, y, compact_d))),
        batch_size=cfg["batch"],
        shuffle=True,
        generator=gen,
        num_workers=workers,
        worker_init_fn=seed_worker,
    )
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    xv, yv = arrays["val"][:2]
    best, epoch_best, history = -1.0, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for batch in loader:
            optim.zero_grad(set_to_none=True)
            loss = model.objective(*(t.to(device) for t in batch))
            require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            optim.step()
            total += loss.item() * len(batch[0])
        alarm, types = predict(model, xv, device)
        fired = (alarm >= cfg["threshold"]).astype("i8")
        final = fired * (types + 1) if model.domains else fired
        score = float(f1(matrix(yv, final, 7 if model.domains else 2)).mean())
        history.append(dict(epoch=epoch, train_loss=total / len(y), validation_macro_F1=score))
        if score > best:
            best, epoch_best = score, epoch
            np.savez(
                run / "best.npz",
                **{k: t.detach().cpu().numpy() for k, t in model.state_dict().items()}
            )
        elif epoch - epoch_best >= cfg["patience"]:
            break
    write_rows(run / "history.csv", history)
    return epoch_best, best


def settings(p, smoke):
    import hashlib

    cfg = dict(CONFIG[p], smoke=smoke)
    if smoke:
        cfg["epochs"] = 1
    return dict(
        config=cfg,
        manifest_sha256=digest(ROOT / "manifest.csv"),
        implementation_sha256=hashlib.sha256(
            (ROOT / "run.py").read_text(encoding="utf-8").encode()
        ).hexdigest(),
    )


def experiment(args):
    p = args.protocol
    run_root = args.out / ("smoke" if args.smoke else "fresh") / p
    if args.action == "recount":
        recount(ROOT, p, args.out / "recount")
        return
    expected = settings(p, args.smoke)
    cfg = expected["config"]
    if args.action == "verify":
        if not verify(p, run_root, args.smoke, expected):
            raise SystemExit(2)
        return
    require(args.raw is not None, "Supply --raw with original CSVs; no archive fallback")
    groups, hashes = tracks(args.raw, ROOT / "manifest.csv", cfg["load_labels"])
    for fold in FOLDS[p]:
        arrays, split = prepare(groups, p, fold)
        if args.smoke:
            arrays = {k: subset(v) for k, v in arrays.items()}
        x, y, _, ids = arrays["test"]
        split.update(
            hashes=hashes,
            evaluated_counts=np.bincount(y).tolist(),
            test_id_hash=digest_array(y, ids),
        )
        if args.action == "prepare":
            dest = args.out / "prepared" / p / fold
            dest.mkdir(parents=True, exist_ok=True)
            dump(dest / "split.json", split)
            print(p, fold, split["counts"])
            continue
        domains = sorted(set(arrays["train"][2].tolist())) if cfg["load_labels"] else []
        for seed in SEEDS:
            run = run_root / str(seed) / fold
            gen = seed_all(seed)
            model = TIC_Former(cfg, split["order"], domains).to(args.device)
            if args.action == "train":
                run.mkdir(parents=True, exist_ok=False)
                dump(run / "split.json", split)
                epoch, best = fit(model, arrays, gen, run, args.device, args.workers)
                meta = dict(
                    seed=seed,
                    fold=fold,
                    settings=expected,
                    workers=args.workers,
                    environment=software(args.device),
                    best_epoch=epoch,
                    val_macro_F1=best,
                    source_domains=domains,
                )
                for name in ("best.npz", "split.json", "history.csv"):
                    meta[name] = digest(run / name)
            else:
                meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
                require(
                    meta["settings"] == expected and meta["seed"] == seed and meta["fold"] == fold,
                    "Configuration mismatch",
                )
                require(
                    json.loads((run / "split.json").read_text(encoding="utf-8")) == split,
                    "Split changed",
                )
                require(meta["best.npz"] == digest(run / "best.npz"), "Checkpoint changed")
            with np.load(run / "best.npz", allow_pickle=False) as state:
                model.load_state_dict(
                    {k: torch.from_numpy(state[k]).to(args.device) for k in state}, strict=True
                )
            alarm, types = predict(model, x, args.device)
            metrics, cm = measure(p, y, alarm, types)
            if args.action == "train":
                np.savez(run / "predictions.npz", y=y, ids=ids, alarm=alarm, types=types)
                meta["predictions.npz"] = digest(run / "predictions.npz")
                dump(run / "run.json", meta)
            else:
                with np.load(run / "predictions.npz", allow_pickle=False) as recorded:
                    for key, value in dict(y=y, ids=ids, alarm=alarm, types=types).items():
                        np.testing.assert_allclose(
                            recorded[key], value, rtol=0, atol=1e-6 if key == "alarm" else 0
                        )
                    require(
                        np.array_equal(recorded["alarm"] >= THRESHOLD, alarm >= THRESHOLD),
                        "Alarm changed",
                    )
            dump(run / (args.action + "_metrics.json"), dict(metrics=metrics, confusion=cm))
            print(p, seed, fold, args.action, "smoke" if args.smoke else metrics, flush=True)
    if args.action in ("train", "evaluate"):
        verify(p, run_root, args.smoke, expected)


def main():
    parser = argparse.ArgumentParser(
        description="TIC-Former: raw-data training and independent verification"
    )
    parser.add_argument("action", choices=["prepare", "train", "evaluate", "verify", "recount"])
    parser.add_argument("protocol", choices=FOLDS)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--smoke", action="store_true", help="One tiny epoch; never counts as evidence"
    )
    args = parser.parse_args()
    if args.smoke and args.action in ("prepare", "recount"):
        parser.error("Smoke mode is for train/evaluate/verify only")
    torch.set_num_threads(2)
    experiment(args)


if __name__ == "__main__":
    main()
