"""Audit the round-1 captures. No addresses, payloads or timestamps enter model inputs."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST = Path(__file__).resolve().parents[1] / "A" / "manifest.csv"


def packet_rows(path, frame, extra_features=None):
    b = np.memmap(path, dtype=np.uint8, mode="r")
    if len(b) < 24 or bytes(b[:4]).hex() != "d4c3b2a1" or struct.unpack_from("<I", b, 20)[0] != 127:
        raise ValueError("Expected classic little-endian microsecond Radiotap pcap")
    off, offsets = 24, []
    size = struct.Struct("<I").unpack_from
    while off + 16 <= len(b):
        n = size(b, off + 8)[0]
        if n < 8 or off + 16 + n > len(b):
            raise ValueError("Invalid captured length")
        offsets.append(off)
        off += n + 16
    if off != len(b):
        raise ValueError("Truncated pcap")
    if not offsets:
        raise ValueError("No frames in capture")
    i = np.asarray(offsets, dtype=np.int64)
    del offsets
    def uint(pos):
        return sum(b[pos + j].astype("int64") << (8*j) for j in range(4))
    ts = uint(i) * 1000000 + uint(i+4)
    # Reproduce the archived floating-point binning; the first five seconds were skipped.
    start = ts[0] / 1e6
    if abs(start - frame.timestamp.iloc[0] + frame.rel_time.iloc[0]) > 1e-5:
        raise ValueError("PCAP time mismatch")
    bins = np.floor((ts / 1e6 - start) / .2).astype(int)
    index = np.rint(frame.rel_time.to_numpy() / .2).astype(int)
    length = uint(i+8)
    pos = i + 16
    rtlen = b[pos+2].astype(int) + 256*b[pos+3].astype(int)
    present = uint(pos+4)
    legacy = (rtlen == 36) & (present == 0xa000402f)
    ht = (rtlen == 39) & (present == 0xa008402b)
    short = np.isin(present, [0x8480b, 0x482f, 0x480f, 0x8482b]) & (rtlen >= 26)
    missing = (present & 32) == 0
    if not (legacy | ht | short).all() or (length <= rtlen + 1).any():
        raise ValueError("Unsupported Radiotap layout: " + str(np.unique(present[~(legacy | ht | short)])))
    signal = b[pos + np.where(short, 22, 30)].view("int8").astype(float)
    fc = pos + rtlen
    subtype = b[fc]
    retry = (b[fc+1] & 8) != 0
    bad = (b[pos + np.where(short, 16, 24)] & 64) != 0
    def count(w=None):
        return np.bincount(bins, weights=w, minlength=index.max()+1)[index].astype(float)
    total, valid = count(), count(~missing)
    if not np.all(total > 0):
        raise ValueError("Empty bin in merged data")
    imputed = count(np.where(missing, -110., signal)) / total
    def group(mask):
        n = count(mask)
        m = count(signal * mask) / np.maximum(n, 1)
        std = np.sqrt(np.maximum(0, count(signal**2 * mask) / np.maximum(n, 1) - m*m))
        return n, m, std
    _, mean, std = group(~missing)
    out = {"valid_rssi": mean, "valid_sd": std, "coverage": valid/total}
    for name, mask in [("beacon", subtype == 128), ("ack", subtype == 212),
                       ("blockack", subtype == 148), ("cts", subtype == 196),
                       ("qos", subtype == 136), ("data", subtype == 8),
                       ("management", (subtype & 12) == 0)]:
        n, m, sd = group(mask & ~missing)
        out[name + "_n"] = n
        out[name + "_rssi"] = m
        out[name + "_sd"] = sd
        out[name + "_retry"] = count(mask & retry) / np.maximum(count(mask), 1)
    out["bad_share"] = count(bad) / total
    # The FCS flag is distinct from a failed software parse. Do not treat
    # corrupted MAC headers as reliable evidence of the transmitter or subtype.
    for name, mask in [("good", ~bad), ("bad", bad), ("legacy", legacy & ~bad),
                       ("ht", ht & ~bad), ("ctrl", ((subtype & 12)==4) & ~bad),
                       ("tx", ((subtype & 12)==8) & ~bad)]:
        n, m, sd = group(mask & ~missing)
        out[name + "_valid"] = n
        out[name + "_dbm"] = m
        out[name + "_spread"] = sd
    out["legacy_error"] = count(bad & legacy)
    out["ht_error"] = count(bad & ht)
    out["no_signal_error"] = count(bad & missing)
    out["data_retry_count"] = count(~bad & retry & ((subtype & 12)==8))
    out["data_total"] = count(~bad & ((subtype & 12)==8))
    out["short_ctrl"] = count(~bad & ((subtype & 12)==4) & (length-rtlen<=20))
    out["long_ctrl"] = count(~bad & ((subtype & 12)==4) & (length-rtlen>20))
    out["legacy_total"] = count(legacy)
    out["ht_total"] = count(ht)
    out["no_signal_total"] = count(missing)
    out["weak_good"] = count(~missing & ~bad & (signal < -75))
    out["weak_bad"] = count(~missing & bad & (signal < -75))
    out["weak_total"] = count(~missing & (signal < -75))
    out["rts"] = count(~bad & (subtype == 180))
    out["cts"] = count(~bad & (subtype == 196))
    out["ba"] = count(~bad & (subtype == 148))
    out["qos"] = count(~bad & (subtype == 136))
    out["legacy_data"] = count(~bad & (subtype == 8))
    out["beacons"] = count(~bad & (subtype == 128))
    if extra_features is not None:
        out.update(extra_features(b, pos, rtlen, ts, bins, index, legacy, ht, signal,
                                  missing, subtype, bad, retry, length))
    matched = total == frame.global_pkt_count.to_numpy()
    observed = frame.global_rssi_mean.to_numpy()
    selected = (valid > 0) & (np.arange(len(valid)) >= 10)
    return pd.DataFrame(out), dict(count_match=float(matched.mean()),
        sentinel_mae=float(np.abs(observed-imputed).mean()), missing_rssi=float(1-valid.sum()/total.sum()),
        measured_dbm=float(mean[selected].mean()), measured_bins=int(selected.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--captures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = pd.read_csv(MANIFEST)
    records, cells = [], []
    for r in manifest.query("dataset == 'self_collected'").itertuples():
        path = args.data / r.filename
        name = r.filename[4:-len("_merged_kpi.csv")]
        label, _, bg, _ = name.split("_")
        df = pd.read_csv(path)
        if (hashlib.sha256(path.read_bytes()).hexdigest() != r.sha256 or
                not df.label.eq(label).all() or not df.bg_bw.eq(bg[2:]).all() or
                not df["round"].eq(1).all() or not np.isfinite(df.iloc[:, 4:]).all().all() or
                not (df.timestamp.diff().dropna() > 0).all()):
            raise ValueError("Invalid capture metadata or checksum: " + name)
        for task, rate in [("main", 1), ("bg", int(bg[2:-1]))]:
            log = json.loads((args.captures / (task+"_"+name+".json")).read_text(encoding="utf-8"))
            st = log["start"]
            if (st["test_start"]["target_bitrate"] != rate * 1000000 or
                    abs(st["timestamp"]["timesecs"] - df.timestamp.iloc[0]) > 6):
                raise ValueError("Traffic metadata mismatch")
        extra, diag = packet_rows(args.captures / ("exp_"+name+".pcap"), df)
        np.savez_compressed(args.out / (name+".npz"), values=extra.values.astype("float32"),
                            columns=np.asarray(extra.columns, dtype=str))
        t = df.iloc[10:]
        ok = t.target_pkt_count > 0
        records.append(dict(label=label, bg=bg, rows=len(df), gaps=int((df.timestamp.diff() > .201).sum()),
                            start=df.timestamp.iloc[0], no_target=float((~ok).mean()),
                            target_valid_dbm=t.target_rssi_mean[ok].mean(), **diag))
        print(name, round(diag["count_match"],4), round(diag["sentinel_mae"],5), flush=True)
        cells.append(dict(label=label, bg=bg, **t.iloc[:, 5:].mean().to_dict(),
                          target_valid_dbm=t.target_rssi_mean[ok].mean(), valid_dbm=diag["measured_dbm"]))
    report = pd.DataFrame(records)
    report["start_minutes"] = (report.start - report.start.min())/60
    report.drop(columns="start").to_csv(args.out/"audit.csv", index=False)
    table = pd.DataFrame(cells)
    table.to_csv(args.out/"means.csv", index=False)
    drifts = []
    for feature in table.columns[2:]:
        v = table.pivot(index="label", columns="bg", values=feature).to_numpy()
        total = v.var()
        if total > 1e-16:
            load, cls = v.mean(0).var()/total, v.mean(1).var()/total
            drifts.append(dict(feature=feature, load=load, category=cls, interaction=1-load-cls,
                               mean_cross_load_range=np.ptp(v, axis=1).mean()))
    pd.DataFrame(drifts).sort_values("load", ascending=False).to_csv(args.out/"drift.csv", index=False)


if __name__ == "__main__":
    main()
