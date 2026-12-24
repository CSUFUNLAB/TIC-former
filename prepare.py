"""Raw CSV -> fold-specific tracks -> windows -> source-only scaling."""

import csv
import hashlib
from pathlib import Path

import numpy as np

LOADS = ("bg2M", "bg10M", "bg20M", "bg35M")
FOLDS = {
    "A": ("all",),
    "B1": ("10db", "20db", "25db", "additional_end_devices", "dynamic_gain", "los", "nlos"),
    "B2": ("constant", "random", "reactive"),
    "C1": ("all",),
    "C2": LOADS,
}
CLASSES = ("clean", "type1", "type2", "type3", "type4", "type5", "type6")
BASE = """rel_time target_rssi_mean target_rssi_std target_iat_mean target_iat_std
global_rssi_mean global_rssi_std target_rate_mean target_rate_std global_is_malformed_mean
global_is_malformed_std target_retry_bit_mean target_retry_bit_std target_nav_duration_mean
target_nav_duration_std target_pkt_count global_nav_duration_mean global_nav_duration_std
global_pkt_count app_throughput_mbps app_jitter_ms app_lost_packets app_total_packets
app_loss_percent""".split()
PREFIX = ["target_rssi", "global_rssi", "target_rate", "target_nav", "global_nav"]
SELF = (
    BASE
    + [p + s for s in ("_cv", "_range_proxy") for p in PREFIX]
    + ["nav_to_rate_ratio", "retry_to_rate_ratio", "loss_to_pkt_ratio"]
)
PUBLIC = """tx_total_pkts tx_total_bytes tx_ucast_pkts tx_ucast_bytes tx_mcast_bcast_pkts
tx_mcast_bcast_bytes tx_failures rx_data_pkts rx_data_bytes rx_ucast_pkts rx_ucast_bytes
rx_mcast_bcast_pkts rx_mcast_bcast_bytes rx_decrypt_succeeds tx_data_pkts_retried
tx_total_pkts_sent tx_pkts_retries tx_pkts_retry_exhausted rx_total_pkts_retried
rate_last_tx_pkt_min rate_last_tx_pkt_max""".split() + [
    p + str(i)
    for p in (
        "per_antenna_rssi_last_rx_data_frame_",
        "per_antenna_avg_rssi_rx_data_frames_",
        "per_antenna_noise_floor_",
        "sinr_per_antenna_",
    )
    for i in range(1, 5)
]
# Full 37-column order for variable attention: time context, PHY, MAC, APP.
ORDER_SELF = [
    0,
    1,
    2,
    5,
    6,
    7,
    8,
    24,
    25,
    26,
    29,
    30,
    31,
    3,
    4,
    *range(9, 19),
    27,
    28,
    32,
    33,
    34,
    35,
    19,
    20,
    21,
    22,
    23,
    36,
]
ORDER_PUBLIC = [*range(19, 37), *range(19)]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def features(rows, private):
    fields = BASE if private else PUBLIC
    x = np.array([[float(r[k] or "nan") for k in fields] for r in rows], dtype=np.float64)
    x[~np.isfinite(x)] = 0
    if private:
        mean = x[:, [1, 5, 7, 13, 16]]
        sd = x[:, [2, 6, 8, 14, 17]]
        x = np.column_stack(
            (
                x,
                sd / (abs(mean) + 1e-6),
                2 * sd,
                x[:, 13] / (abs(x[:, 7]) + 1e-6),
                x[:, 11] / (abs(x[:, 7]) + 1e-6),
                x[:, 21] / (x[:, 22] + 1e-6),
            )
        )
    if x.shape[1] != 37 or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return x.astype("f4")


def tracks(raw, manifest, private):
    source = "self_collected" if private else "jamshield"
    with manifest.open(encoding="utf-8-sig") as f:
        entries = [r for r in csv.DictReader(f) if r["dataset"] == source]
    if len(set(r["filename"] for r in entries)) != len(entries) or len(entries) != (
        28 if private else 20
    ):
        raise ValueError("Incomplete or duplicate manifest")
    groups, hashes = [], {}
    for item in entries:
        name = item["filename"]
        path = raw / name
        hashes[name] = digest(path)
        if hashes[name] != item["sha256"]:
            raise ValueError("Wrong SHA256: " + name)
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != int(item["rows"]):
            raise ValueError("Wrong row count: " + name)
        if private:
            label, load = name.split("_")[1], name.split("_")[3]
            if any(
                (r["label"].lower(), "bg" + r["bg_bw"], r["round"]) != (label, load, "1")
                for r in rows
            ):
                raise ValueError("Label or load mismatch: " + name)
            rows.sort(key=lambda r: float(r["timestamp"]))
            groups.append(
                (name, 0, CLASSES.index(label), LOADS.index(load), features(rows[10:], True))
            )
        else:
            y = int(not name.startswith("data_benign_"))
            stations = {}
            for r in rows:
                if float(r["attack"]) != y:
                    raise ValueError("attack mismatch: " + name)
                stations.setdefault(r["station"], []).append(r)
            for sid, block in enumerate(stations.values()):
                block.sort(key=lambda r: float(r["sample"]))
                if len(block) >= 10:
                    groups.append((name, sid, y, 0, features(block, False)))
    if private and (
        len({(y, d) for _, _, y, d, _ in groups}) != 28
        or sum(len(g[-1]) - 9 for g in groups) != 41457
    ):
        raise ValueError("Table I mismatch")
    return groups, hashes


def split_ranges(protocol, fold, name, y, d, n):
    if protocol == "C1":
        b = int(0.8 * n)
        a = int(0.8 * b)
    elif protocol == "C2":
        a, b = (0, 0) if LOADS[d] == fold else (int(0.8 * n), n)
    elif protocol == "A" or y == 0:
        b = int(0.7 * n)
        a = int(0.8 * b)
    else:
        stem = Path(name).stem.lower()
        (domain,) = [
            k
            for k in FOLDS[protocol]
            if (stem.endswith("_" + k) if protocol == "B1" else stem.startswith(k + "_"))
        ]
        a, b = (0, 0) if domain == fold else (int(0.8 * n), n)
    return {"train": [0, a], "val": [a, b], "test": [b, n]}


def prepare(groups, protocol, fold):
    private = protocol.startswith("C")
    stride = 1 if private else 5
    parts = {k: [] for k in ("train", "val", "test")}
    cuts = []
    for gid, (name, station, y, d, x) in enumerate(groups):
        spans = split_ranges(protocol, fold, name, y, d, len(x))
        cuts.append(dict(file=name, station_index=station, rows=spans, offset=10 if private else 0))
        for k, (start, stop) in spans.items():
            if stop - start < 10:
                continue
            starts = np.arange(start, stop - 9, stride)
            w = x[starts[:, None] + np.arange(10)]
            parts[k].append(
                (
                    w,
                    np.full(len(w), y),
                    np.full(len(w), d),
                    np.column_stack((np.full(len(w), gid), starts)),
                )
            )
    arrays = {}
    for k, blocks in parts.items():
        x, y, d, ids = [np.concatenate(v) for v in zip(*blocks)]
        if set(y) != set(range(7 if private else 2)):
            raise ValueError("Missing class in " + k)
        if protocol == "C2" and not np.all((d == LOADS.index(fold)) == (k == "test")):
            raise ValueError("Invalid held-out domain")
        if k == "train":
            mu = x.mean((0, 1), dtype="f8")
            sd = x.std((0, 1), dtype="f8")
            sd[sd < 1e-8] = 1.0
        arrays[k] = (((x - mu) / sd).astype("f4"), y.astype("i8"), d.astype("i8"), ids)
    return arrays, dict(
        boundaries=cuts,
        mean=mu.tolist(),
        scale=sd.tolist(),
        stride=stride,
        features=SELF if private else PUBLIC,
        order=ORDER_SELF if private else ORDER_PUBLIC,
        counts={k: np.bincount(v[1]).tolist() for k, v in arrays.items()},
    )
