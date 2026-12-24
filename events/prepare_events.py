"""Build C1 and C2 event inputs from aligned Round1 CSVs and offline captures."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from audit_c2_raw import MANIFEST, packet_rows
from capture_c2_v9 import physical
from capture_c2_v15 import extra
from capture_c2_v16 import profile


def recordings(data, captures):
    rows = pd.read_csv(MANIFEST).query("dataset == 'self_collected'")
    if len(rows) != 28 or not rows.filename.is_unique:
        raise ValueError("Expected 28 distinct Round1 files in the manifest")
    pairs = []
    for row in rows.itertuples():
        csv = data / row.filename
        if hashlib.sha256(csv.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"KPI checksum mismatch: {csv.name}")
        pcap = captures / row.filename.replace("_merged_kpi.csv", ".pcap")
        if not pcap.is_file():
            raise FileNotFoundError(pcap)
        pairs.append((csv, pcap))
    return pairs


def extract_recording(csv, pcap, out):
    frame = pd.read_csv(csv, usecols=["timestamp", "rel_time", "global_pkt_count", "global_rssi_mean"])

    def summaries(*args):
        return {**physical(*args), **extra(*args), **profile(*args)}

    table, diag = packet_rows(pcap, frame, summaries)
    if diag["count_match"] < .99:
        raise ValueError(f"PCAP/KPI packet counts disagree: {pcap.name}")
    # Only capture9 includes the common radio summaries. Preserve column order.
    dual = table.columns.str.startswith(("dual_", "clock_", "swing_"))
    dist = table.columns.str.startswith("dist_")
    for version, mask in [(9, ~(dual | dist)), (15, dual), (16, dist)]:
        subset = table.loc[:, mask]
        np.savez_compressed(out / f"capture{version}" / (pcap.stem[4:] + ".npz"),
                            values=subset.to_numpy(np.float32),
                            columns=np.asarray(subset.columns, dtype=str))
    return diag["count_match"]


def build_views(data, stats, out):
    import c2_events
    import c2_packet
    import prepare
    import tic_former_c1_c2_prepare as c1
    from ticformer.c2_align import extract
    from ticformer.c2_moments import local as moments
    from ticformer.c2_profile import local as distributions

    for source, version, transform in [(9, 11, extract), (15, 15, moments), (16, 16, distributions)]:
        print(f"Preparing c2_v{version}", flush=True)
        c2_packet.prepare(SimpleNamespace(data=data, capture=stats / f"capture{source}",
                                         cache=out / f"c2_v{version}"), transform)
    c2_events.prepare(SimpleNamespace(data=stats, events=out / "c2_v17"))
    prepare.build_self(data, out / "C1", "C1")
    c1.prepare(SimpleNamespace(root=out, out=out / "v21", protocol="C1"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Extracted Round1 KPI directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--captures", type=Path, help="Directory of matching exp_*.pcap files")
    source.add_argument("--stats", type=Path, help="Reuse capture9, capture15 and capture16 under this directory")
    parser.add_argument("--out", type=Path, default=Path("local_data"), help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    if args.captures:
        pairs = recordings(args.data, args.captures)
        for version in (9, 15, 16):
            (args.out / f"capture{version}").mkdir(parents=True)
        for i, (csv, pcap) in enumerate(pairs, 1):
            match = extract_recording(csv, pcap, args.out)
            print(f"{i}/{len(pairs)} {pcap.name} count_match={match:.6f}", flush=True)
    build_views(args.data, args.stats or args.out, args.out)


if __name__ == "__main__":
    main()
