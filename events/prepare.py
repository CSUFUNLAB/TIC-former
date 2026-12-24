"""Regenerate experiment inputs from local KPI CSVs."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from historical.test_data.data_pre_C2 import BASE24_FEATURES, DERIVED13_FEATURES

DOMAINS = ("bg2M", "bg10M", "bg20M", "bg35M")
LABELS = ("clean", "type1", "type2", "type3", "type4", "type5", "type6")
EXPECTED = (
    (1481, 1478, 1478, 1480), (1478, 1480, 1479, 1479),
    (1479, 1483, 1480, 1480), (1483, 1483, 1479, 1479),
    (1481, 1482, 1483, 1481), (1482, 1480, 1479, 1480),
    (1483, 1484, 1483, 1480),
)
FEATURES = list(BASE24_FEATURES) + list(DERIVED13_FEATURES)


def features(frame):
    x = frame[BASE24_FEATURES].apply(pd.to_numeric, errors="raise").copy()
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0)
    eps = 1e-6
    for name, base in (("target_rssi", "target_rssi"), ("global_rssi", "global_rssi"),
                       ("target_rate", "target_rate"), ("target_nav", "target_nav_duration"),
                       ("global_nav", "global_nav_duration")):
        x[name+"_cv"] = x[base+"_std"] / (x[base+"_mean"].abs() + eps)
        x[name+"_range_proxy"] = 2*x[base+"_std"]
    x["nav_to_rate_ratio"] = x.target_nav_duration_mean / (x.target_rate_mean.abs()+eps)
    x["retry_to_rate_ratio"] = x.target_retry_bit_mean / (x.target_rate_mean.abs()+eps)
    x["loss_to_pkt_ratio"] = x.app_lost_packets / (x.app_total_packets+eps)
    return x[FEATURES].to_numpy(dtype=np.float32)


def read_runs(root, transform=features):
    runs = {}
    counts = np.zeros((7, 4), dtype=int)
    records = 0
    for y, label in enumerate(LABELS):
        for d, domain in enumerate(DOMAINS):
            paths = list(root.glob(f"exp_{label}_*_{domain}_round1_merged_kpi.csv"))
            if len(paths) != 1:
                raise ValueError(f"Expected one matching round1 CSV for {label}/{domain}; found {paths}")
            frame = pd.read_csv(paths[0])
            if "timestamp" in frame:
                frame = frame.sort_values("timestamp", kind="stable")
            if not frame.label.astype(str).str.lower().eq(label).all():
                raise ValueError(f"Unexpected labels in {paths[0].name}")
            records += len(frame)
            x = transform(frame.iloc[10:])
            counts[y, d] = len(x)-9
            runs[y, d] = x
    if records != 41989 or counts.tolist() != [list(row) for row in EXPECTED]:
        raise ValueError(f"Data do not match Table I: records={records}, counts={counts.tolist()}")
    print(f"Verified Table I: {records} KPI records, {counts.sum()} pre-split windows")
    return runs


def windows(x):
    if len(x) < 10:
        raise ValueError("Segment shorter than one window")
    return np.lib.stride_tricks.sliding_window_view(x, 10, axis=0).transpose(0,2,1).copy()


def build_self(data, out, protocol):
    runs = read_runs(data)
    folds = [None] if protocol == "C1" else list(range(4))
    for holdout in folds:
        entries = {k: [] for k in ("train", "val", "test")}
        for (y, d), x in runs.items():
            n = len(x)
            if holdout is None:
                b = int(.8*n)
                a = int(.8*b)
                pieces = {"train": x[:a], "val": x[a:b], "test": x[b:]}
            elif d == holdout:
                pieces = {"test": x}
            else:
                a = int(.8*n)
                pieces = {"train": x[:a], "val": x[a:]}
            for split, segment in pieces.items():
                w = windows(segment)
                entries[split].append((w, np.full(len(w), y, dtype=np.int64),
                                       np.full(len(w), d, dtype=np.int64)))
        arrays = {split: tuple(np.concatenate(z) for z in zip(*parts))
                  for split, parts in entries.items()}
        scaler = StandardScaler().fit(arrays["train"][0].reshape(-1, len(FEATURES)))
        folder = out if holdout is None else out / ("fold_"+DOMAINS[holdout])
        folder.mkdir(parents=True, exist_ok=False) if not folder.exists() else None
        assert holdout is None or holdout not in arrays["train"][2] and holdout not in arrays["val"][2]
        for split, (x,y,d) in arrays.items():
            destination = folder / (split+"_data")
            destination.mkdir(exist_ok=False)
            np.save(destination / (split+"_X.npy"), scaler.transform(x.reshape(-1,37)).reshape(x.shape).astype(np.float32))
            np.save(destination / (split+"_y.npy"), y)
            np.save(destination / (split+"_y_bg.npy"), d)
        np.savez(folder/"scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
        (folder/"metadata.json").write_text(json.dumps(dict(protocol=protocol,
            feature_names=FEATURES, num_features=37, num_classes=7, num_bg_classes=4,
            seq_len=10, stride=1, holdout_domain=None if holdout is None else DOMAINS[holdout],
            split_counts={k:len(v[1]) for k,v in arrays.items()}),indent=2),encoding="utf-8")
        print(folder.name, {k:len(v[1]) for k,v in arrays.items()})


def build_public(data, out, protocol, balance, feature_mode):
    modules={"A":"data_pre_jamshield","B1":"data_pre_B1","B2":"data_pre_B2"}
    m=importlib.import_module("historical.test_data."+modules[protocol])
    m.INPUT_DIR=str(data)
    m.OUTPUT_DIR=str(out)
    m.FEATURE_MODE=feature_mode
    m.BALANCE_TRAIN_BINARY=balance
    # Exact historical window/split functions are retained for checkpoint replay.
    m.main()
    if protocol == "A":
        from sklearn.model_selection import train_test_split
        train_dir, val_dir = out/"train_data", out/"val_data"
        val_dir.mkdir(exist_ok=False)
        labels = np.load(train_dir/"train_y.npy", allow_pickle=False)
        tr, va = train_test_split(np.arange(len(labels)), test_size=.2, random_state=42, stratify=labels)
        for key in ("X", "y", "y_bg"):
            src = train_dir/("train_"+key+".npy")
            arr = np.load(src, allow_pickle=False)
            np.save(src, arr[tr])
            np.save(val_dir/("val_"+key+".npy"), arr[va])
        z = train_dir/"train_z.npy"
        if z.exists():
            arr = np.load(z, allow_pickle=True)  # only own generated metadata
            np.save(z, arr[tr])
            np.save(val_dir/"val_z.npy", arr[va])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--protocol",choices=["A","B1","B2","C1","C2"],required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--balance",choices=["true","false"],default="true")
    p.add_argument("--feature-mode",choices=["raw37","mi20"],default="raw37")
    a=p.parse_args()
    if not a.data.is_dir() or a.out.exists():
        p.error("Input must exist and output must be a new directory.")
    if a.protocol.startswith("C"):
        build_self(a.data,a.out,a.protocol)
    else:
        build_public(a.data,a.out,a.protocol,a.balance=="true",a.feature_mode)


if __name__=="__main__":
    main()



