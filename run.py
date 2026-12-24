"""TIC-Former: standalone training and verification entry point."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


# ----- prepare.py -----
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
# Protocol-layer variable order for variable attention (PHY -> MAC -> APP).
# rel_time (index 0) is used in the temporal stream only, excluded from the variable mask.
ORDER_SELF = [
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
    entries = [r for r in json.loads(manifest.read_text(encoding="utf-8")) if r["dataset"] == source]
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


def transfer_group(protocol, name):
    stem = Path(name).stem.lower()
    (key,) = [
        k for k in FOLDS[protocol]
        if (stem.endswith("_" + k) if protocol == "B1" else stem.startswith(k + "_"))
    ]
    return key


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
        domain = transfer_group(protocol, name)
        a, b = (0, 0) if domain == fold else (int(0.8 * n), n)
    return {"train": [0, a], "val": [a, b], "test": [b, n]}


def prepare(groups, protocol, fold):
    private = protocol.startswith("C")
    transfer = protocol in ("B1", "B2")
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
            # JamShield has no load labels. Only source attacks have a proxy domain.
            domain = d
            if transfer:
                domain = -1
                if k == "train" and y:
                    domain = FOLDS[protocol].index(transfer_group(protocol, name))
            parts[k].append(
                (
                    w,
                    np.full(len(w), y),
                    np.full(len(w), domain),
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
    domain_counts = {}
    if transfer:
        _, y, d, _ = arrays["train"]
        if not np.array_equal(d >= 0, y == 1):
            raise ValueError("Incorrect source domain mask")
        domain_counts = {FOLDS[protocol][int(i)]: int((d == i).sum()) for i in np.unique(d[d >= 0])}
        if set(domain_counts) != set(FOLDS[protocol]) - {fold}:
            raise ValueError("Held-out or missing source domain")
    return arrays, dict(
        proxy_train_counts=domain_counts,
        boundaries=cuts,
        mean=mu.tolist(),
        scale=sd.tolist(),
        stride=stride,
        features=SELF if private else PUBLIC,
        order=ORDER_SELF if private else ORDER_PUBLIC,
        counts={k: np.bincount(v[1]).tolist() for k, v in arrays.items()},
    )


# ----- experiments/common/model/TIC_Former.py -----
"""TIC-Former reference reconstruction. Formula numbers refer to the accepted paper."""

import math

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-6


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, strength):
        ctx.strength = strength
        return z.view_as(z)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.strength * grad, None


def supervised_contrast(z, y, domain, temperature):
    same = y[:, None] == y[None, :]
    known = domain >= 0
    pos = same & (domain[:, None] != domain[None, :]) & known[:, None] & known[None, :]
    active = pos.any(1)
    if not active.any():
        return z.sum() * 0
    u = F.normalize(z, dim=1)
    logits = (u @ u.T / temperature)[active]
    # Same-class same-domain pairs, including self, are neither positives nor negatives.
    logp = logits.masked_fill((same & ~pos)[active], -torch.inf).log_softmax(1)
    chosen = pos[active]
    return -(logp.masked_fill(~chosen, 0).sum(1) / chosen.sum(1)).mean()


def direction_mask(size):
    # (20) row=query, column=key, ordered from lower to higher layers.
    return torch.full((size, size), -torch.inf).triu(1)


class QKV(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.proj = nn.Linear(width, 3 * width)

    def forward(self, x):
        n, t, w = x.shape
        q, k, v = self.proj(x).view(n, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        return q @ k.transpose(-2, -1) / math.sqrt(k.size(-1)), v

    @staticmethod
    def join(x):
        return x.transpose(1, 2).flatten(2)


class MCDA(nn.Module):
    def __init__(self, width, heads, beta):
        super().__init__()
        self.moment = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, width))
        self.scale = nn.Linear(width * 2, 1)
        self.attention = QKV(width, heads)
        self.beta = beta

    def forward(self, e):
        mu = e.mean(1, keepdim=True)
        std = ((e - mu).square().mean(1, keepdim=True) + EPS).sqrt()  # (9)
        s = self.moment(torch.cat((mu, std), -1))  # (10)
        sigma = F.softplus(self.scale(torch.cat((s.expand_as(e), e), -1))) + EPS  # (11)
        t = torch.arange(e.size(1), device=e.device)
        kernel = torch.exp(-0.5 * ((t[:, None] - t[None, :]) / sigma).square())  # (12)
        p = (kernel / (kernel.sum(-1, keepdim=True) + EPS)).unsqueeze(1)  # (13)
        score, v = self.attention(e)  # (14)
        a = (score + self.beta * (p + EPS).log()).softmax(-1)  # (15)
        time = QKV.join(a @ v)  # (16)
        series = score.softmax(-1)
        # (25) sum over keys and time; mean over heads and samples.
        kl = ((p - series) * (p.clamp_min(1e-30).log() - score.log_softmax(-1))).sum((-1, -2))
        return time, kl.mean()


class DualBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w, h = cfg["width"], cfg["heads"]
        self.mcda = MCDA(w, h, cfg["beta"])
        self.variable = QKV(w, h)
        self.mlp = nn.Sequential(
            nn.Linear(w, cfg["ff"]), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(cfg["ff"], w)
        )
        self.norm_t, self.norm_v = nn.LayerNorm(w), nn.LayerNorm(w)
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, time, var, mask):
        t, assoc = self.mcda(time)
        scores, v = self.variable(var)  # (18)
        weights = (scores + mask).softmax(-1)  # (19)
        transformed = self.mlp(QKV.join(weights @ v))  # (21)
        return (
            self.norm_t(time + self.dropout(t)),
            self.norm_v(var + self.dropout(transformed)),
            assoc,
        )


class TIC_Former(nn.Module):
    def __init__(self, cfg, order, domains):
        super().__init__()
        self.cfg = cfg
        w = cfg["width"]
        self.register_buffer("order", torch.tensor(order))
        self.register_buffer("mask", direction_mask(len(order)))
        self.time = nn.Linear(37, w)
        self.var = nn.Linear(10, w)
        self.blocks = nn.ModuleList(DualBlock(cfg) for _ in range(cfg["layers"]))
        self.gate = nn.Linear(2 * w, w)
        self.alarm = nn.Linear(w, 2)
        self.type_head = nn.Linear(w, 6)
        self.domains = domains
        self.has_types = cfg["protocol"].startswith("C")
        if domains:
            self.discriminators = nn.ModuleList(
                nn.Sequential(nn.Linear(w + c, w), nn.GELU(), nn.Linear(w, len(domains)))
                for c in ((2, 6) if self.has_types else (2,))
            )

    def forward(self, x):
        t = self.time(x)
        v = self.var(x.index_select(2, self.order).transpose(1, 2))
        assoc = []
        for block in self.blocks:
            t, v, loss = block(t, v, self.mask)
            assoc.append(loss)
        t, v = t.mean(1), v.mean(1)  # (17), (22)
        g = self.gate(torch.cat((t, v), 1)).sigmoid()  # (23)
        z = g * t + (1 - g) * v  # (24)
        return self.alarm(z), self.type_head(z), z, torch.stack(assoc).mean()

    def objective(self, x, y, d):
        alarm, types, z, assoc = self(x)
        jam = y > 0
        tasks = [(alarm, jam.long(), z, d)]
        if self.has_types and jam.any():
            tasks.append((types[jam], y[jam] - 1, z[jam], d[jam]))
        loss = self.cfg["aux"] * assoc
        for i, (logits, target, rep, domain) in enumerate(tasks):
            loss = loss + F.cross_entropy(logits, target)
            known = domain >= 0
            if self.domains and known.any():
                code = F.one_hot(target[known], logits.size(1)).to(rep.dtype)
                rev = GRL.apply(rep[known], self.cfg["grl"])
                pred = self.discriminators[i](torch.cat((rev, code), 1))  # (26)
                loss = loss + self.cfg["bg"] * F.cross_entropy(pred, domain[known])
                loss = loss + self.cfg["con"] * supervised_contrast(
                    rep, target, domain, self.cfg["temperature"]
                )
        return loss  # (27)


# ----- verify.py -----
"""Independent scoring: predictions -> counts -> folds -> seeds. No training imports."""

import csv
import json
from statistics import mean, stdev
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
THRESHOLD, TOLERANCE = 0.5, 0.02
PRIMARY = {
    "A": "positive_F1",
    "B1": "positive_F1",
    "B2": "binary_macro_F1",
    "C1": "E2E_macro_F1",
    "C2": "E2E_macro_F1",
}
TARGETS = {
    "A": {
        "accuracy": 0.969,
        "precision": 0.988,
        "recall": 0.966,
        "positive_F1": 0.977,
        "FAR": 0.025,
        "FNR": 0.034,
    },
    "B1": {"positive_F1": 0.938, "FAR": 0.021, "FNR": 0.082},
    "B2": {"binary_macro_F1": 0.954, "FAR": 0.066, "FNR": 0.069},
    "C1": {"alarm_F1": 0.989, "FAR": 0.083, "type_macro_F1": 0.927, "E2E_macro_F1": 0.921},
    "C2": {
        "alarm_F1": 0.957,
        "type_macro_F1": 0.887,
        "E2E_macro_F1": 0.858,
        "bg2M": 0.863,
        "bg10M": 0.902,
        "bg20M": 0.793,
        "bg35M": 0.875,
    },
}
PAPER_SD = {
    "B1": {"positive_F1": 0.010, "FAR": 0.008, "FNR": 0.009},
    "B2": {"binary_macro_F1": 0.005, "FAR": 0.011, "FNR": 0.008},
    "C1": {"alarm_F1": 0.006, "FAR": 0.006, "type_macro_F1": 0.009, "E2E_macro_F1": 0.008},
    "C2": {
        "alarm_F1": 0.005,
        "type_macro_F1": 0.011,
        "E2E_macro_F1": 0.009,
        "bg2M": 0.010,
        "bg10M": 0.008,
        "bg20M": 0.014,
        "bg35M": 0.012,
    },
}
TABLE = {"A": "V", "B1": "VI", "B2": "VI", "C1": "II", "C2": "IV"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matrix(y, pred, n):
    require(y.shape == pred.shape and y.ndim == 1 and len(y) > 0, "Bad dimensions")
    require(
        all(a.dtype.kind in "iu" and a.min() >= 0 and a.max() < n for a in (y, pred)), "Bad labels"
    )
    return np.bincount(y * n + pred, minlength=n * n).reshape(n, n)


def f1(cm):
    require(cm.dtype.kind in "iu" and cm.min() >= 0 and cm.sum() > 0, "Invalid counts")
    den = cm.sum(0) + cm.sum(1)
    return np.divide(2.0 * cm.diagonal(), den, out=np.zeros(len(cm)), where=den > 0)


def measure(p, y, alarm, types):
    require(
        alarm.shape == y.shape and np.isfinite(alarm).all() and np.all((alarm >= 0) & (alarm <= 1)),
        "Invalid probabilities",
    )
    fired = (alarm >= THRESHOLD).astype("i8")
    jam = y > 0
    binary = matrix(jam.astype("i8"), fired, 2)
    tn, fp, fn, tp = map(int, binary.flat)
    scores = dict(FAR=fp / max(1, tn + fp), FNR=fn / max(1, tp + fn))
    if not p.startswith("C"):
        require(np.array_equal(y, jam), "Nonbinary target")
        scores.update(
            accuracy=(tn + tp) / len(y),
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, tp + fn),
            positive_F1=f1(binary)[1],
            binary_macro_F1=f1(binary).mean(),
        )
        return scores, {"binary": binary.tolist()}
    # Stage 2 is evaluated on ALL actual interference, regardless of the alarm.
    type_cm = matrix(y[jam] - 1, types[jam], 6)
    final = matrix(y, fired * (types + 1), 7)
    scores.update(
        alarm_F1=f1(binary)[1], type_macro_F1=f1(type_cm).mean(), E2E_macro_F1=f1(final).mean()
    )
    return scores, dict(alarm=binary.tolist(), type=type_cm.tolist(), final=final.tolist())


def summary(p, method, key, values, ref, source):
    private = p.startswith("C")
    labels = CLASSES if private else ("clean", "interference")
    if key == "type_macro_F1":
        labels = CLASSES[1:]
    elif key in ("FAR", "alarm_F1"):
        labels = ("clean", "interference")
    mu = mean(values.values())
    gap = abs(mu - ref)
    sd_val = stdev(values.values()) if len(values) == 3 else ""
    ref_sd = PAPER_SD.get(p, {}).get(key, "N/A")
    sd_gap = abs(sd_val - ref_sd) if (sd_val != "" and ref_sd != "N/A") else "N/A"
    return dict(
        protocol=p,
        table=TABLE[p],
        method=method,
        metric_name=key,
        classes="|".join(labels),
        positive_class="interference" if len(labels) == 2 and key != "binary_macro_F1" else "N/A",
        stage1_threshold=(
            "not used"
            if key == "type_macro_F1"
            else (
                "not recoverable from counts"
                if source.startswith("archive") and private
                else THRESHOLD
            )
        ),
        aggregation="fixed fold" if key in LOADS else "equal fold mean then equal seed mean",
        seed42=values.get("42", ""),
        seed43=values.get("43", ""),
        seed44=values.get("44", ""),
        mean=mu,
        sample_sd=sd_val,
        sd_formula="sqrt(sum((seed_mean-grand_mean)^2)/(n-1)), n=3" if len(values) == 3 else "N/A",
        paper=ref,
        paper_sd=ref_sd,
        signed_gap=mu - ref,
        abs_gap=gap,
        sd_gap=sd_gap,
        exact_match=gap <= 1e-6,
        tolerance=TOLERANCE,
        within_tolerance=gap <= TOLERANCE + 1e-12,
        sd_within_tolerance=(sd_gap <= TOLERANCE + 1e-12) if sd_gap != "N/A" else True,
        pre_rounding_tolerance=True,
        comparison_scope="separate_proxy_protocol_only" if not p.startswith("C") else "fixed_config_reference_comparison",
        data_access="public_jamshield" if not p.startswith("C") else "public_release_v1.0-data",
        model_scope="TIC-Former single model only (no baseline retraining)",
        config_mode="fixed-reconstruction",
        integrity_status="passed",
        paper_reproduction_claimed=False,
        environment=f"{platform.platform()}|py{platform.python_version()}|torch{torch.__version__}|np{np.__version__}|workers=0",
        source=source,
    )


def recount(root, p, out):
    archive = root / "archive"
    records = {}
    if p.startswith("C"):
        for key, item in json.loads((archive / (p + ".json")).read_text(encoding="utf-8")).items():
            name = {"tic": "TIC-Former + event prior", "ensemble": "V22 Combined (ensemble)"}.get(
                key, item["name"]
            )
            records[name] = (item["paper"], item["counts"])
        if p == "C2":
            records["TIC-Former Direct"] = (
                TARGETS[p][PRIMARY[p]],
                json.loads((archive / "direct.json").read_text(encoding="utf-8")),
            )
    else:
        with (archive / "comparison.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["protocol"] == p:
                    records[r["method"]] = (float(r["paper"]), {})
        with (archive / "folds.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["protocol"] == p:
                    group = records[r["method"]][1].setdefault(r["seed"], {})
                    require(r["fold"] not in group, "Duplicate fold")
                    group[r["fold"]] = np.array(
                        [int(r[k]) for k in ("tn", "fp", "fn", "tp")]
                    ).reshape(2, 2)
    rows = []
    for method, (target, counts) in records.items():
        values = {}
        require(
            set(counts) == ({"ensemble"} if method.startswith("V22") else {"42", "43", "44"}),
            "Missing seeds",
        )
        for seed, folds in counts.items():
            require(set(folds) == set(FOLDS[p]), "Missing fold")
            n = 7 if p.startswith("C") else 2
            require(all(np.shape(cm) == (n, n) for cm in folds.values()), "Bad dimensions")
            scores = [f1(np.array(cm)) for cm in folds.values()]
            values[seed] = mean(float(s[1] if p in ("A", "B1") else s.mean()) for s in scores)
        row = summary(p, method, PRIMARY[p], values, target, "archive_counts_only")
        rows.append(row)
        print(p, method, round(row["mean"], 6), "archive only")
    write_rows(out / p / "scores.csv", rows)


def verify(p, folder, smoke, expected):
    results, fold_rows = {}, []
    for seed in SEEDS:
        results[seed] = {}
        for fold in FOLDS[p]:
            run = folder / str(seed) / fold
            meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
            require(
                meta["settings"] == expected and meta["seed"] == seed and meta["fold"] == fold,
                "Wrong configuration: " + str(run),
            )
            for k in ("best.npz", "predictions.npz", "history.csv", "split.json", "batches.csv"):
                require(meta[k] == digest(run / k), "File changed: " + str(run / k))
            split = json.loads((run / "split.json").read_text(encoding="utf-8"))
            if p in ("B1", "B2"):
                counts = split["proxy_train_counts"]
                require(
                    set(counts) == set(FOLDS[p]) - {fold}
                    and min(counts.values()) > 0
                    and sum(counts.values()) == split["counts"]["train"][1]
                    and meta["source_domains"] == [i for i,k in enumerate(FOLDS[p]) if k != fold],
                    "Incorrect training domains",
                )
            with (run / "history.csv").open(encoding="utf-8") as f:
                history = list(csv.DictReader(f))
            val = [float(item["validation_macro_F1"]) for item in history]
            require(
                len(val) > 0
                and np.isfinite(val).all()
                and int(np.argmax(val)) + 1 == meta["best_epoch"]
                and max(val) == meta["val_macro_F1"],
                "Bad checkpoint selection",
            )
            cfg = expected["config"]
            check_batches(run, meta, split, len(history))
            require(
                len(val) == cfg["epochs"] or len(val) - meta["best_epoch"] == cfg["patience"],
                "Incomplete training",
            )
            with np.load(run / "predictions.npz", allow_pickle=False) as data:
                y, ids = data["y"], data["ids"]
                require(
                    np.bincount(y).tolist() == split["evaluated_counts"]
                    and len(np.unique(ids, axis=0)) == len(y),
                    "Bad test set",
                )
                if not smoke:
                    require(
                        split["counts"]["test"] == split["evaluated_counts"], "Incomplete test set"
                    )
                require(digest_array(y, ids) == split["test_id_hash"], "Test identity mismatch")
                vals, cm = measure(p, y, data["alarm"], data["types"])
                logged = json.loads((run / "train_metrics.json").read_text(encoding="utf-8"))
                require(
                    cm == logged["confusion"] and vals == logged["metrics"],
                    "Training report differs",
                )
                report = run / "evaluate_metrics.json"
                if report.exists():
                    require(json.loads(report.read_text(encoding="utf-8")) == logged,
                            "Checkpoint evaluation differs")
            results[seed][fold] = vals
            fold_rows.append(
                dict(protocol=p, seed=seed, fold=fold, **vals, confusion=json.dumps(cm))
            )
    rows = []
    method_label = (
        "B1-proxy: TIC-Former (positive-class-only proxy objective)"
        if p == "B1"
        else (
            "B2-proxy: TIC-Former (positive-class-only proxy objective)"
            if p == "B2"
            else ("A-approx: TIC-Former (non-equivalent split)" if p == "A" else "TIC-Former")
        )
    )
    for key, ref in TARGETS[p].items():
        values = {
            str(s): (
                v[key][PRIMARY[p]] if key in LOADS else mean(float(f[key]) for f in v.values())
            )
            for s, v in results.items()
        }
        row = summary(
            p,
            method_label,
            key,
            values,
            ref,
            "smoke_not_evidence" if smoke else "fresh_predictions",
        )
        if smoke:
            for field in (
                "paper",
                "paper_sd",
                "signed_gap",
                "abs_gap",
                "sd_gap",
                "exact_match",
                "within_tolerance",
                "sd_within_tolerance",
            ):
                row[field] = "N/A"
        rows.append(row)
    manifest_path = folder / "artifact_manifest.sha256"
    if manifest_path.exists():
        verify_artifact_manifest(folder, expected)
    write_rows(folder / "folds.csv", fold_rows)
    write_rows(folder / "scores.csv", rows)
    if smoke:
        print(p, "smoke only; not paper verification")
        return True
    for r in rows:
        print(
            p,
            r["metric_name"],
            f"mean={r['mean']:.6f}",
            f"sd={r['sample_sd']:.6f}" if r["sample_sd"] != "" else "sd=N/A",
            f"paper={r['paper']}",
            f"paper_sd={r['paper_sd']}",
            f"signed_gap={r['signed_gap']:+.6f}",
            f"abs_gap={r['abs_gap']:.6f}",
            f"sd_gap={r['sd_gap']}",
            f"scope={r['comparison_scope']}",
        )
    return True


def create_artifact_manifest(p, folder, smoke, expected):
    manifest_path = folder / "artifact_manifest.sha256"
    require(not manifest_path.exists(), "artifact_manifest.sha256 already exists")
    require((folder / "scores.csv").is_file() and (folder / "folds.csv").is_file(), "Run verify first")
    lines = [
        f"# snapshot={expected['snapshot']} protocol={p} smoke={smoke}",
        f"{expected['implementation_sha256']}  run.py",
        f"{expected['config_sha256']}  configs.json",
        f"{expected['manifest_sha256']}  manifest.json",
        f"{expected['requirements_sha256']}  requirements.txt",
    ]
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.sha256":
            lines.append(f"{digest(path)}  {path.relative_to(folder).as_posix()}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_artifact_manifest(folder, expected):
    manifest_path = folder / "artifact_manifest.sha256"
    anchor = {
        "run.py": expected["implementation_sha256"],
        "configs.json": expected["config_sha256"],
        "manifest.json": expected["manifest_sha256"],
        "requirements.txt": expected["requirements_sha256"],
    }
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        recorded, rel = line.split("  ", 1)
        if rel in anchor:
            require(anchor[rel] == recorded, "Anchor mismatch: " + rel)
        else:
            target = folder / rel
            require(target.is_file(), "Missing artifact: " + rel)
            require(digest(target) == recorded, "Artifact tampered: " + rel)


def digest_array(y, ids):
    import hashlib

    return hashlib.sha256(y.tobytes() + ids.tobytes()).hexdigest()


# ----- train.py -----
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
DOMAIN_AXIS = {"A": None, "B1": "link_scenario", "B2": "jammer_family", "C1": "load", "C2": "load"}
CONFIG = {
    p: dict(BASE_CFG, protocol=p, threshold=THRESHOLD, domain_axis=DOMAIN_AXIS[p])
    for p in FOLDS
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
    from importlib import metadata

    locked = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "-")):
            pkg, ver = line.split("==", 1)
            locked[pkg] = metadata.version(pkg)
    return dict(
        python=sys.version,
        python_implementation=platform.python_implementation(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        platform=platform.platform(),
        device=device,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        threads=torch.get_num_threads(),
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        locked_packages=locked,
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


def source_domains(cfg, d):
    if cfg["domain_axis"] is None:
        return []
    domains = np.unique(d[d >= 0]).tolist()
    require(len(domains) >= 2, "Need at least two training domains")
    return domains


def encode_domains(domains, d):
    compact_d = np.full_like(d, -1)
    for index, original in enumerate(domains):
        compact_d[d == original] = index
    if domains and not np.array_equal(d >= 0, compact_d >= 0):
        raise ValueError("Unknown training domain")
    return compact_d


class DomainBalancedSampler:
    """Uniform source domains, with shuffled cyclic queues per task class."""
    def __init__(self, y, d, size, generator):
        self.gen = generator
        self.size = min(size, len(y))
        self.steps = math.ceil(len(y) / self.size)
        self.groups = []
        for domain in np.unique(d[d >= 0]):
            self.groups.append([np.flatnonzero((d == domain) & (y == label))
                                for label in np.unique(y[d >= 0])])
        self.clean = np.flatnonzero(d < 0)
        self.nclean = round(self.size * len(self.clean) / len(y))
        require(len(self.groups) >= 2 and all(len(q) for g in self.groups for q in g),
                "Need multiple source domains covering every supervised class")
        require(self.size - self.nclean >= sum(map(len, self.groups)), "Batch too small")

    def __len__(self):
        return self.steps

    def cycle(self, pool):
        while True:
            yield from pool[torch.randperm(len(pool), generator=self.gen).numpy()].tolist()

    def __iter__(self):
        queues = [[self.cycle(q) for q in group] for group in self.groups]
        clean = self.cycle(self.clean) if self.nclean else None
        # Rotate remainder slots across domains and then classes.
        n = len(queues)
        offset = int(torch.randint(n * len(queues[0]), (1,), generator=self.gen))
        for _ in range(self.steps):
            batch = [next(clean) for _ in range(self.nclean)]
            for _ in range(self.size - self.nclean):
                group = queues[offset % n]
                batch.append(next(group[(offset // n) % len(group)]))
                offset += 1
            yield [batch[i] for i in torch.randperm(self.size, generator=self.gen).tolist()]


def check_batches(run, meta, split, epochs):
    domains = meta["source_domains"]
    n = split["training_size"]
    size = meta["settings"]["config"]["batch"]
    steps = math.ceil(n / size)
    total = 0
    with (run / "batches.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            e, b = divmod(total, steps)
            require((int(row["epoch"]), int(row["batch"])) == (e + 1, b + 1), "Batch order")
            counts = [int(row["d" + str(d)]) for d in domains]
            unknown = int(row["unlabeled"])
            expected = min(size, n if domains else n - b * size)
            require(unknown >= 0 and unknown + sum(counts) == expected, "Batch size")
            if domains:
                require(len(counts) >= 2 and min(counts) > 0 and max(counts)-min(counts) <= 1,
                        "Batch domain imbalance")
            total += 1
    require(total == epochs * steps, "Incomplete batch log")


def fit(model, arrays, gen, run, device, workers):
    cfg = model.cfg
    x, y, d, _ = arrays["train"]
    compact_d = encode_domains(model.domains, d)
    sampling = dict(batch_size=cfg["batch"], shuffle=True)
    if model.domains:
        sampling = dict(batch_sampler=DomainBalancedSampler(y, compact_d, cfg["batch"], gen))
    loader = DataLoader(
        TensorDataset(*map(torch.from_numpy, (x, y, compact_d))),
        **sampling,
        generator=gen,
        num_workers=workers,
        worker_init_fn=seed_worker,
    )
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    xv, yv = arrays["val"][:2]
    best, epoch_best, history, batches = -1.0, 0, [], []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        seen = 0
        for number, batch in enumerate(loader, 1):
            counts = torch.bincount(batch[2] + 1, minlength=len(model.domains) + 1).tolist()
            if model.domains:
                require(min(counts[1:]) > 0 and max(counts[1:])-min(counts[1:]) <= 1,
                        "Missing or imbalanced training domain")
            row = dict(epoch=epoch, batch=number, unlabeled=counts[0])
            row.update({"d" + str(d): c for d, c in zip(model.domains, counts[1:])})
            batches.append(row)
            seen += len(batch[0])
            optim.zero_grad(set_to_none=True)
            loss = model.objective(*(t.to(device) for t in batch))
            require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            optim.step()
            total += loss.item() * len(batch[0])
        alarm, types = predict(model, xv, device)
        fired = (alarm >= cfg["threshold"]).astype("i8")
        final = fired * (types + 1) if model.has_types else fired
        score = float(f1(matrix(yv, final, 7 if model.has_types else 2)).mean())
        history.append(dict(epoch=epoch, train_loss=total / seen, validation_macro_F1=score))
        if score > best:
            best, epoch_best = score, epoch
            np.savez(
                run / "best.npz",
                **{k: t.detach().cpu().numpy() for k, t in model.state_dict().items()}
            )
        elif epoch - epoch_best >= cfg["patience"]:
            break
    write_rows(run / "history.csv", history)
    write_rows(run / "batches.csv", batches)
    return epoch_best, best


def settings(p, smoke):
    import hashlib

    require(json.loads((ROOT / "configs.json").read_text(encoding="utf-8")) == CONFIG,
            "configs.json differs from run.CONFIG")
    cfg = dict(CONFIG[p], smoke=smoke,
               sampler="shuffle" if p == "A" else "domain_class_balanced")
    if smoke:
        cfg["epochs"] = 1
    return dict(
        config=cfg,
        snapshot="static-v3",
        config_sha256=digest(ROOT / "configs.json"),
        requirements_sha256=digest(ROOT / "requirements.txt"),
        manifest_sha256=digest(ROOT / "manifest.json"),
        implementation_sha256=hashlib.sha256(
            (ROOT / "run.py").read_text(encoding="utf-8").encode()
        ).hexdigest(),
    )


def check_environment(device, workers):
    from importlib import metadata

    require(sys.platform in ("linux", "win32"), "Supported only on Linux/Windows x86_64")
    require(platform.machine().lower() in ("amd64", "x86_64"), "Requires x86_64/AMD64")
    require(sys.version_info[:2] == (3, 11), "Requires Python 3.11")
    require(platform.python_implementation() == "CPython", "Requires CPython")
    require(np.__version__ == "1.26.4", "Requires numpy==1.26.4")
    require(str(torch.__version__).startswith("2.6.0"), "Requires torch 2.6.0")
    if device == "cuda":
        require(torch.cuda.is_available() and torch.version.cuda is not None, "CUDA unavailable")
    require(workers == 0, "Requires --workers 0 for deterministic execution")
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "-")):
            pkg, ver = line.split("==", 1)
            if pkg == "torch":
                require(metadata.version(pkg).startswith(ver.split("+")[0]), f"Package {pkg}=={ver} required")
            else:
                require(metadata.version(pkg) == ver, f"Package {pkg}=={ver} required")


def experiment(args):
    if args.action == "all":
        for act in ("prepare", "train", "evaluate", "verify"):
            sub = argparse.Namespace(**vars(args))
            sub.action = act
            experiment(sub)
        return
    p = args.protocol
    run_root = args.out / ("smoke" if args.smoke else "fresh") / p
    if args.action == "recount":
        recount(ROOT, p, args.out / "recount")
        return
    check_environment(args.device, args.workers)
    expected = settings(p, args.smoke)
    cfg = expected["config"]
    if args.action == "verify":
        if not verify(p, run_root, args.smoke, expected):
            raise SystemExit(2)
        return
    if args.action == "create-manifest":
        create_artifact_manifest(p, run_root, args.smoke, expected)
        return
    require(args.raw is not None, "Supply --raw with original CSVs; no archive fallback")
    groups, hashes = tracks(args.raw, ROOT / "manifest.json", p.startswith("C"))
    for fold in FOLDS[p]:
        arrays, split = prepare(groups, p, fold)
        if args.smoke:
            arrays = {k: subset(v) for k, v in arrays.items()}
        x, y, _, ids = arrays["test"]
        split.update(
            training_size=len(arrays["train"][1]),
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
        domains = source_domains(cfg, arrays["train"][2])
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
                for name in ("best.npz", "split.json", "history.csv", "batches.csv"):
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
    parser.add_argument("action", choices=["prepare", "train", "evaluate", "verify", "create-manifest", "recount", "all"])
    parser.add_argument("protocol", choices=FOLDS)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--smoke", action="store_true", help="One tiny epoch; never counts as evidence"
    )
    parser.add_argument("--list", action="store_true", help="List protocols and score paths")
    if sys.argv[1:] == ["--list"]:
        for p, folds in FOLDS.items():
            print(p, ",".join(folds), f"runs/fresh/{p}/scores.csv")
        return
    args = parser.parse_args()
    if args.smoke and args.action in ("prepare", "recount"):
        parser.error("Smoke mode is for train/evaluate/verify only")
    torch.set_num_threads(2)
    experiment(args)


if __name__ == "__main__":
    main()
