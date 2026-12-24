"""Rebuild JamShield RAW37 partitions from the 20 original CSVs."""
import argparse
import csv
import hashlib
import importlib
from pathlib import Path

import numpy as np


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
            arr = np.load(z, allow_pickle=False)
            np.save(z, arr[tr])
            np.save(val_dir/"val_z.npy", arr[va])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("local_data"))
    p.add_argument("--protocol", choices=("A","B1","B2"), nargs="+", default=["A","B1","B2"])
    args = p.parse_args()
    with Path(__file__).with_name("manifest.csv").open(encoding="utf-8-sig") as fp:
        expected = {r["filename"]: r["sha256"] for r in csv.DictReader(fp)}
    if len(expected)!=20 or set(expected)!={f.name for f in args.raw.glob("*.csv")}:
        p.error("Supply exactly the 20 CSV files in manifest.csv")
    for name, digest in expected.items():
        if hashlib.sha256((args.raw/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Different CSV: "+name)
    if len(set(args.protocol))!=len(args.protocol) or any((args.out/v).exists() for v in args.protocol):
        p.error("Choose new output folders")
    for protocol in args.protocol:
        out = args.out/protocol
        build_public(args.raw.resolve(), out, protocol, True, "raw37")
        print("Prepared", protocol, flush=True)


if __name__ == "__main__":
    main()
