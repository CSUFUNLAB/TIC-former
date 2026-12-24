"""Offline C2 frame distributions. No addresses, sequence numbers or payloads."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from audit_c2_raw import packet_rows


def profile(b, pos, rtlen, ts, bins, index, legacy, ht, signal, missing,
            subtype, bad, retry, length):
    out = {}
    def hist(name, mask, code, n):
        h = np.bincount(bins[mask]*n + code[mask], minlength=(bins.max()+1)*n)
        h = h.reshape(-1, n)[index]
        for j in range(n):
            out["dist_"+name+"_"+str(j)] = h[:, j]
    data = (subtype & 12) == 8
    ctrl = (subtype & 12) == 4
    size = length - rtlen
    sizebin = np.searchsorted([16, 20, 28, 32, 40, 60, 80, 128, 200, 256, 400,
                               640, 1000, 1400, 1500, 1540, 1550, 1600], size)
    for name, mask in (("lost", bad), ("tx", data & ~bad), ("retry", data & retry & ~bad),
                       ("ok", ~bad), ("ht", ht & ~bad)):
        hist("size_"+name, mask, sizebin, 19)
    level = np.searchsorted(np.arange(-96, -23, 3), signal)
    for name, mask in (("ok", ~bad), ("err", bad), ("legacy", legacy & ~bad),
                       ("legacyerr", legacy & bad), ("ht", ht & ~bad), ("hterr", ht & bad),
                       ("tx", data & ~bad), ("retry", data & retry & ~bad),
                       ("ctrl", ctrl & ~bad), ("ack", (subtype == 212) & ~bad),
                       ("cts", (subtype == 196) & ~bad), ("ba", (subtype == 148) & ~bad),
                       ("beacon", (subtype == 128) & ~bad)):
        hist("db_"+name, mask & ~missing, level, 26)
    # Adjacent outcomes, restricted to one bin, including unknown-signal frames.
    state = np.select([bad & missing, bad, missing, ctrl, data & retry, data],
                      [0, 1, 2, 3, 4, 5], default=6)
    hist("transition", np.r_[False, np.diff(bins) == 0],
         7*np.roll(state, 1)+state, 49)
    # Rate-conditioned error and retry distributions for legacy frames.
    rate = np.searchsorted([2,4,11,12,18,22,24,36,48,72,96], b[pos+25])
    for name, mask in (("ok", ~bad), ("err", bad), ("retry", ~bad & retry & data),
                       ("data", ~bad & data), ("beacon", ~bad & (subtype == 128))):
        hist("phy_"+name, mask & legacy, rate, 12)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("local_data/capture16"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = pd.read_csv(Path(__file__).parent/"docs/data_manifest.csv")
    for r in manifest.query("dataset=='self_collected'").itertuples():
        csv = a.data/r.filename
        if hashlib.sha256(csv.read_bytes()).hexdigest() != r.sha256:
            raise ValueError("Input hash mismatch")
        name = r.filename[4:-len("_merged_kpi.csv")]
        df = pd.read_csv(csv, usecols=["timestamp","rel_time","global_pkt_count","global_rssi_mean"])
        table, diag = packet_rows(a.captures/("exp_"+name+".pcap"), df, profile)
        if diag["count_match"] < .99:
            raise ValueError("Unaligned capture")
        table = table.filter(regex="^dist_")
        np.savez_compressed(a.out/(name+".npz"), values=table.to_numpy(np.float32),
                            columns=np.asarray(table.columns, dtype=str))
        print(name, diag["count_match"], flush=True)


if __name__ == "__main__":
    main()
