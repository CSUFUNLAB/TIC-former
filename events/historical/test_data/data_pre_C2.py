import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample, shuffle


# =========================================================
# 1) Config (Protocol C2: Leave-One-Background-Out)
# =========================================================
RANDOM_SEED = 42

# C2 domains
BACKGROUND_KEYS = ["bg2M", "bg10M", "bg20M", "bg35M"]
HOLDOUT_DOMAINS = ["bg2M", "bg10M", "bg20M", "bg35M"]  # one fold per holdout
TEST_INCLUDE_SEEN_DOMAINS = False  # False: test only holdout; True: seen+holdout
BALANCE_TEST_PER_DOMAIN = True      # only works when TEST_INCLUDE_SEEN_DOMAINS=True

# Optional per-domain training multipliers
TRAIN_MULTIPLIERS = {
    "bg2M": 1.0,
    "bg10M": 1.0,
    "bg20M": 1.0,
    "bg35M": 1.0,
}

# Task setup
ENABLE_UDA = False

# ===== Binary task switch: clean(0) vs type1/jam(1) =====
BINARY_CLASSIFICATION = True
CLEAN_LABEL = 0
TARGET_JAM_TYPE = 1  # clean vs type1/jam

SEQ_LENGTH = 10
STRIDE = 1
WARMUP_ROWS = 10
GROUP_BY_STATION = False
STRICT_WINDOW_LABEL = False

# Feature mode: raw37 / mi20
FEATURE_MODE = "raw37"

# Optional clipping for robust training (set 0.0 to disable)
FEATURE_CLIP_QUANTILE = 0.001

# Optional Stage-1 prior rebalance (oversample clean class in train only)
BALANCE_TRAIN_FOR_STAGE1 = False
TARGET_CLEAN_RATIO = 0.35
MAX_CLEAN_OVERSAMPLE_FACTOR = 8.0
BALANCE_RANDOM_STATE = 42

# Scaler fit base:
# True  -> fit scaler on unbalanced train before clean oversampling
# False -> fit scaler on final train after oversampling
SCALER_FIT_ON_UNBALANCED_TRAIN = True

# ===== Round3 only =====
ROUND_TAG = "round1"
INPUT_GLOB = f"*{ROUND_TAG}*_merged_kpi.csv"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_input_dir():
    # 允许你手动指定绝对路径；为空则自动探测
    round3_override = ""
    if round3_override and os.path.isdir(round3_override):
        return round3_override

    cands = []
    if os.path.basename(SCRIPT_DIR).lower() == "test_data":
        cands.append(os.path.join(SCRIPT_DIR, "Final_KPI_Dataset"))
        cands.append(os.path.join(os.path.dirname(SCRIPT_DIR), "kpi采集", "Final_KPI_Dataset"))
        cands.append(os.path.join(os.path.dirname(SCRIPT_DIR), "Final_KPI_Dataset"))
        cands.append(os.path.join(SCRIPT_DIR, "Labeled_Dataset2"))
    else:
        cands.append(os.path.join(SCRIPT_DIR, "kpi采集", "Final_KPI_Dataset"))
        cands.append(os.path.join(SCRIPT_DIR, "Final_KPI_Dataset"))
        cands.append(os.path.join(SCRIPT_DIR, "test_data", "Final_KPI_Dataset"))
        cands.append(os.path.join(SCRIPT_DIR, "Labeled_Dataset2"))
        

    for d in cands:
        if os.path.isdir(d):
            return d
    return cands[0]


def _resolve_output_base():
    if os.path.basename(SCRIPT_DIR).lower() == "test_data":
        return SCRIPT_DIR
    return os.path.join(SCRIPT_DIR, "test_data")


INPUT_DIR = _resolve_input_dir()
OUTPUT_BASE_DIR = _resolve_output_base()

if BINARY_CLASSIFICATION:
    EXP_NAME = f"TICFormer_C2_LOBO_Binary_clean_vs_type{TARGET_JAM_TYPE}_{FEATURE_MODE}_{ROUND_TAG}"
else:
    EXP_NAME = f"TICFormer_C2_LOBO_7Class_{FEATURE_MODE}_{ROUND_TAG}"

OUTPUT_ROOT = os.path.join(OUTPUT_BASE_DIR, f"Ready_Data_{EXP_NAME}")

# Source label mapping
LABEL_MAPPING = {
    "clean": 0,
    "jam": 1,   # round3 通常用 jam
    "type1": 1,
    "type2": 2,
    "type3": 3,
    "type4": 4,
    "type5": 5,
    "type6": 6,
}


# =========================================================
# 2) Feature definitions
# =========================================================
BASE24_FEATURES = [
    "rel_time",
    "target_rssi_mean",
    "target_rssi_std",
    "target_iat_mean",
    "target_iat_std",
    "global_rssi_mean",
    "global_rssi_std",
    "target_rate_mean",
    "target_rate_std",
    "global_is_malformed_mean",
    "global_is_malformed_std",
    "target_retry_bit_mean",
    "target_retry_bit_std",
    "target_nav_duration_mean",
    "target_nav_duration_std",
    "target_pkt_count",
    "global_nav_duration_mean",
    "global_nav_duration_std",
    "global_pkt_count",
    "app_throughput_mbps",
    "app_jitter_ms",
    "app_lost_packets",
    "app_total_packets",
    "app_loss_percent",
]

DERIVED13_FEATURES = [
    "target_rssi_cv",
    "global_rssi_cv",
    "target_rate_cv",
    "target_nav_cv",
    "global_nav_cv",
    "target_rssi_range_proxy",
    "global_rssi_range_proxy",
    "target_rate_range_proxy",
    "target_nav_range_proxy",
    "global_nav_range_proxy",
    "nav_to_rate_ratio",
    "retry_to_rate_ratio",
    "loss_to_pkt_ratio",
]

RAW37_FEATURES = BASE24_FEATURES + DERIVED13_FEATURES

MI20_FEATURES = [
    "target_rssi_std",
    "global_rssi_std",
    "target_rate_mean",
    "target_rate_std",
    "target_retry_bit_mean",
    "target_retry_bit_std",
    "target_nav_duration_mean",
    "target_nav_duration_std",
    "global_is_malformed_mean",
    "global_is_malformed_std",
    "app_jitter_ms",
    "app_loss_percent",
    "target_rssi_cv",
    "global_rssi_cv",
    "target_rate_cv",
    "target_nav_cv",
    "target_rssi_range_proxy",
    "global_rssi_range_proxy",
    "retry_to_rate_ratio",
    "nav_to_rate_ratio",
]


def get_feature_names():
    m = str(FEATURE_MODE).strip().lower()
    if m == "raw37":
        return RAW37_FEATURES
    if m == "mi20":
        return MI20_FEATURES
    raise ValueError(f"Unsupported FEATURE_MODE: {FEATURE_MODE}. Choose from [raw37, mi20].")


FINAL_FEATURES = get_feature_names()
NUM_FEATURES = len(FINAL_FEATURES)


# =========================================================
# 3) Helpers
# =========================================================
def infer_bg_key_from_filename(path):
    name = os.path.basename(path).lower()
    for bg in BACKGROUND_KEYS:
        if bg.lower() in name:
            return bg
    return None


def infer_label_from_filename(path):
    name = os.path.basename(path).lower()
    if "exp_clean_" in name:
        return 0
    if "exp_jam_" in name:
        return 1
    m = re.search(r"exp_type([0-9]+)_", name)
    if m:
        v = int(m.group(1))
        if 0 <= v <= 6:
            return v
    return None


def keep_file_for_task(path):
    if not BINARY_CLASSIFICATION:
        return True
    y = infer_label_from_filename(path)
    return y in (CLEAN_LABEL, TARGET_JAM_TYPE)


def to_binary_clean_vs_type1(y):
    # y contains only clean(0) and target jam type(1)
    return (y == TARGET_JAM_TYPE).astype(np.int64)


def safe_numeric_fill(df):
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) > 0:
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
        df[num_cols] = df[num_cols].fillna(0.0)
    return df


def clip_feature_outliers(df, feature_cols, q):
    if q is None or float(q) <= 0.0:
        return df
    q = float(q)
    if q >= 0.5:
        return df

    df = df.copy()
    cols = [c for c in feature_cols if c in df.columns]
    if len(cols) == 0:
        return df

    low = df[cols].quantile(q)
    high = df[cols].quantile(1.0 - q)
    df[cols] = df[cols].clip(lower=low, upper=high, axis=1)
    return df


def map_labels(label_series):
    if np.issubdtype(label_series.dtype, np.number):
        arr = label_series.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            bad = np.where(~np.isfinite(arr))[0][:10].tolist()
            raise ValueError(f"label has non-finite values, idx={bad}")

        arr_round = np.rint(arr)
        bad_nonint = np.where(np.abs(arr - arr_round) > 1e-6)[0]
        if len(bad_nonint) > 0:
            bad = bad_nonint[:10].tolist()
            raise ValueError(f"numeric labels are not integers, idx={bad}")

        arr_int = arr_round.astype(np.int64)
        bad_range = np.where((arr_int < 0) | (arr_int > 6))[0]
        if len(bad_range) > 0:
            bad = bad_range[:10].tolist()
            raise ValueError(f"numeric labels out of range [0,6], idx={bad}")
        return arr_int

    s = label_series.astype(str).str.strip().str.lower()
    mapped = s.map(LABEL_MAPPING)

    if mapped.isna().any():
        s_num = pd.to_numeric(s, errors="coerce")
        ok_num = s_num.notna() & (np.abs(s_num - np.rint(s_num)) < 1e-6)
        s_num_int = s_num.where(ok_num).astype("Int64")
        mapped2 = mapped.copy()
        na_mask = mapped2.isna()
        mapped2.loc[na_mask] = s_num_int.loc[na_mask]
        mapped = mapped2

    if mapped.isna().any():
        bad = mapped[mapped.isna()].index[:10].tolist()
        raise ValueError(f"label mapping failed, unknown labels, idx={bad}")

    arr = mapped.to_numpy(dtype=np.int64)
    bad_range = np.where((arr < 0) | (arr > 6))[0]
    if len(bad_range) > 0:
        bad = bad_range[:10].tolist()
        raise ValueError(f"mapped labels out of range [0,6], idx={bad}")
    return arr


def build_kpi_features(df):
    df = df.copy()
    eps = 1e-6

    for c in BASE24_FEATURES:
        if c not in df.columns:
            df[c] = 0.0

    df["target_rssi_cv"] = df["target_rssi_std"] / (df["target_rssi_mean"].abs() + eps)
    df["global_rssi_cv"] = df["global_rssi_std"] / (df["global_rssi_mean"].abs() + eps)
    df["target_rate_cv"] = df["target_rate_std"] / (df["target_rate_mean"].abs() + eps)
    df["target_nav_cv"] = df["target_nav_duration_std"] / (df["target_nav_duration_mean"].abs() + eps)
    df["global_nav_cv"] = df["global_nav_duration_std"] / (df["global_nav_duration_mean"].abs() + eps)

    df["target_rssi_range_proxy"] = 2.0 * df["target_rssi_std"]
    df["global_rssi_range_proxy"] = 2.0 * df["global_rssi_std"]
    df["target_rate_range_proxy"] = 2.0 * df["target_rate_std"]
    df["target_nav_range_proxy"] = 2.0 * df["target_nav_duration_std"]
    df["global_nav_range_proxy"] = 2.0 * df["global_nav_duration_std"]

    df["nav_to_rate_ratio"] = df["target_nav_duration_mean"] / (df["target_rate_mean"].abs() + eps)
    df["retry_to_rate_ratio"] = df["target_retry_bit_mean"] / (df["target_rate_mean"].abs() + eps)
    df["loss_to_pkt_ratio"] = df["app_lost_packets"] / (df["app_total_packets"].abs() + eps)

    feats = FINAL_FEATURES
    for c in feats:
        if c not in df.columns:
            df[c] = 0.0

    df = clip_feature_outliers(df, feats, FEATURE_CLIP_QUANTILE)
    df = safe_numeric_fill(df)
    return df, feats


def create_sequences_xy_z(X, y, z, seq_length, stride=1, strict_label=False):
    if len(X) < seq_length:
        return (
            np.empty((0, seq_length, X.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, z.shape[1]), dtype=object),
            0,
        )

    xs, ys, zs = [], [], []
    dropped = 0
    for i in range(0, len(X) - seq_length + 1, stride):
        y_win = y[i:i + seq_length]
        if strict_label and np.any(y_win != y_win[-1]):
            dropped += 1
            continue

        xs.append(X[i:i + seq_length])
        ys.append(y_win[-1])
        zs.append(z[i + seq_length - 1])

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(zs, dtype=object),
        int(dropped),
    )


def stratified_resample_xyz(X, y, z, n_samples, replace):
    strat = y if len(np.unique(y)) > 1 else None
    Xr, yr, zr = resample(
        X, y, z,
        n_samples=n_samples,
        replace=replace,
        random_state=RANDOM_SEED,
        stratify=strat
    )
    return Xr, yr, zr


def class_hist(y):
    if len(y) == 0:
        return {}
    out = {}
    for c in sorted(np.unique(y)):
        out[int(c)] = int(np.sum(y == c))
    return out


def binary_hist(y, clean_label=0):
    y = np.asarray(y)
    if len(y) == 0:
        return {"clean": 0, "jam": 0, "jam_ratio": 0.0}
    n_clean = int(np.sum(y == clean_label))
    n_jam = int(np.sum(y != clean_label))
    jam_ratio = float(n_jam / max(1, len(y)))
    return {"clean": n_clean, "jam": n_jam, "jam_ratio": jam_ratio}


def rebalance_train_clean_ratio(
    X_train,
    y_train,
    y_bg_train,
    clean_label=0,
    target_clean_ratio=0.35,
    max_clean_oversample_factor=8.0,
    random_state=42,
):
    y_train = np.asarray(y_train)
    clean_idx = np.where(y_train == clean_label)[0]
    jam_idx = np.where(y_train != clean_label)[0]

    before = binary_hist(y_train, clean_label=clean_label)
    info = {
        "applied": False,
        "before": before,
        "after": before,
        "extra_clean_added": 0,
        "reason": "",
    }

    if len(clean_idx) == 0 or len(jam_idx) == 0:
        info["reason"] = "clean or jam class missing"
        return X_train, y_train, y_bg_train, info

    target_clean_ratio = float(target_clean_ratio)
    target_clean_ratio = min(max(target_clean_ratio, 1e-3), 0.95)
    desired_clean = int(round((target_clean_ratio / (1.0 - target_clean_ratio)) * len(jam_idx)))

    if desired_clean <= len(clean_idx):
        info["reason"] = "current clean count already >= target"
        return X_train, y_train, y_bg_train, info

    max_extra = int(round(len(clean_idx) * (float(max_clean_oversample_factor) - 1.0)))
    need_extra = desired_clean - len(clean_idx)
    extra_n = min(need_extra, max(0, max_extra))
    if extra_n <= 0:
        info["reason"] = "max oversample factor reached"
        return X_train, y_train, y_bg_train, info

    rng = np.random.RandomState(int(random_state))
    extra_idx = rng.choice(clean_idx, size=extra_n, replace=True)
    all_idx = np.concatenate([np.arange(len(y_train)), extra_idx], axis=0)

    X_new = X_train[all_idx]
    y_new = y_train[all_idx]
    y_bg_new = y_bg_train[all_idx]
    X_new, y_new, y_bg_new = shuffle(X_new, y_new, y_bg_new, random_state=int(random_state))

    info["applied"] = True
    info["extra_clean_added"] = int(extra_n)
    info["reason"] = "clean oversampled for Stage-1 stability"
    info["after"] = binary_hist(y_new, clean_label=clean_label)
    return X_new, y_new, y_bg_new, info


# =========================================================
# 4) Build domain cache
# =========================================================
def build_domain_cache(all_files):
    domain_cache = {bg: {"X": [], "y": [], "z": []} for bg in BACKGROUND_KEYS}
    cache_stats = {
        bg: {"raw_rows": 0, "seq_total": 0, "seq_kept": 0, "seq_dropped_boundary": 0}
        for bg in BACKGROUND_KEYS
    }
    file_stats = []

    print("\n" + "=" * 100)
    print(f"{'Build Domain Cache':^100}")
    print("=" * 100)

    for f in all_files:
        bg_key = infer_bg_key_from_filename(f)
        if bg_key is None:
            print(f"[!] bg key not recognized from filename, skip: {os.path.basename(f)}")
            continue

        try:
            df = pd.read_csv(f)
            df = safe_numeric_fill(df)
            if WARMUP_ROWS > 0:
                df = df.iloc[WARMUP_ROWS:].reset_index(drop=True)

            if len(df) == 0:
                continue

            if GROUP_BY_STATION and "station" in df.columns:
                grouped = list(df.groupby("station", sort=False))
            else:
                grouped = [("merged_no_group", df)]

            file_kept = 0
            file_dropped = 0
            file_rows = 0

            for station, sub_df in grouped:
                sub_df = sub_df.sort_values("sample") if "sample" in sub_df.columns else sub_df
                sub_df = sub_df.reset_index(drop=True)
                if len(sub_df) < SEQ_LENGTH:
                    continue

                sub_df, feats = build_kpi_features(sub_df)

                if "label" in sub_df.columns:
                    y_raw = map_labels(sub_df["label"])
                else:
                    y_infer = infer_label_from_filename(f)
                    if y_infer is None:
                        raise ValueError(f"cannot infer label from filename: {os.path.basename(f)}")
                    y_raw = np.full((len(sub_df),), int(y_infer), dtype=np.int64)

                if BINARY_CLASSIFICATION:
                    keep_mask = np.isin(y_raw, [CLEAN_LABEL, TARGET_JAM_TYPE])
                    if int(np.sum(keep_mask)) == 0:
                        continue
                    sub_df = sub_df.iloc[np.where(keep_mask)[0]].reset_index(drop=True)
                    y_vals = to_binary_clean_vs_type1(y_raw[keep_mask])  # clean->0, type1/jam->1
                else:
                    y_vals = y_raw

                if len(sub_df) < SEQ_LENGTH:
                    continue

                X_vals = sub_df[feats].to_numpy(dtype=np.float32)

                if "bg_bw" in sub_df.columns:
                    bg_vals = sub_df["bg_bw"].astype(str).to_numpy()
                else:
                    bg_vals = np.array([bg_key] * len(sub_df), dtype=object)

                if "round" in sub_df.columns:
                    round_vals = sub_df["round"].to_numpy()
                else:
                    round_vals = np.zeros(len(sub_df), dtype=np.int64)

                z_vals = np.column_stack([bg_vals, round_vals]).astype(object)

                xs, ys, zs, dropped = create_sequences_xy_z(
                    X_vals, y_vals, z_vals, SEQ_LENGTH, stride=STRIDE, strict_label=STRICT_WINDOW_LABEL
                )
                if len(ys) == 0:
                    continue

                domain_cache[bg_key]["X"].append(xs)
                domain_cache[bg_key]["y"].append(ys)
                domain_cache[bg_key]["z"].append(zs)

                file_rows += int(len(sub_df))
                file_kept += int(len(ys))
                file_dropped += int(dropped)
                cache_stats[bg_key]["raw_rows"] += int(len(sub_df))
                cache_stats[bg_key]["seq_total"] += int(max(0, len(X_vals) - SEQ_LENGTH + 1))
                cache_stats[bg_key]["seq_kept"] += int(len(ys))
                cache_stats[bg_key]["seq_dropped_boundary"] += int(dropped)

            file_stats.append(
                {
                    "file": os.path.basename(f),
                    "bg": bg_key,
                    "rows_after_warmup": file_rows,
                    "windows_kept": file_kept,
                    "windows_dropped": file_dropped,
                }
            )
        except Exception as e:
            print(f"[!] failed, skip file: {os.path.basename(f)} | error={e}")

    for bg in BACKGROUND_KEYS:
        if len(domain_cache[bg]["X"]) == 0:
            domain_cache[bg]["X"] = np.empty((0, SEQ_LENGTH, NUM_FEATURES), dtype=np.float32)
            domain_cache[bg]["y"] = np.empty((0,), dtype=np.int64)
            domain_cache[bg]["z"] = np.empty((0, 2), dtype=object)
        else:
            domain_cache[bg]["X"] = np.concatenate(domain_cache[bg]["X"], axis=0)
            domain_cache[bg]["y"] = np.concatenate(domain_cache[bg]["y"], axis=0)
            domain_cache[bg]["z"] = np.concatenate(domain_cache[bg]["z"], axis=0)

        print(
            f"[*] {bg:<6s} | samples={len(domain_cache[bg]['y']):>7d} | "
            f"class_hist={class_hist(domain_cache[bg]['y'])} | "
            f"dropped_boundary={cache_stats[bg]['seq_dropped_boundary']}"
        )

    return domain_cache, cache_stats, file_stats


# =========================================================
# 5) Single fold
# =========================================================
def run_one_fold(domain_cache, cache_stats, holdout_bg):
    train_domains = [bg for bg in BACKGROUND_KEYS if bg != holdout_bg and TRAIN_MULTIPLIERS.get(bg, 0.0) > 0]
    if len(train_domains) == 0:
        raise RuntimeError(f"no train domains for holdout={holdout_bg}, check TRAIN_MULTIPLIERS")

    if TEST_INCLUDE_SEEN_DOMAINS:
        test_domains = train_domains + [holdout_bg]
    else:
        test_domains = [holdout_bg]

    bg_mapping = {}
    for d in train_domains:
        bg_mapping[d] = len(bg_mapping)
    for d in BACKGROUND_KEYS:
        if d not in bg_mapping:
            bg_mapping[d] = len(bg_mapping)

    # Train assemble
    tr_X_list, tr_y_list, tr_ybg_list = [], [], []
    for bg in train_domains:
        Xb = domain_cache[bg]["X"]
        yb = domain_cache[bg]["y"]
        zb = domain_cache[bg]["z"]

        if len(yb) == 0:
            continue

        mult = float(TRAIN_MULTIPLIERS.get(bg, 1.0))
        if mult != 1.0:
            n_samples = max(1, int(len(yb) * mult))
            Xb, yb, zb = stratified_resample_xyz(
                Xb, yb, zb, n_samples=n_samples, replace=(n_samples > len(yb))
            )

        tr_X_list.append(Xb)
        tr_y_list.append(yb)
        tr_ybg_list.append(np.full(len(yb), bg_mapping[bg], dtype=np.int64))

    if len(tr_X_list) == 0:
        raise RuntimeError(f"no train samples for holdout={holdout_bg}")

    X_train_raw = np.concatenate(tr_X_list, axis=0)
    y_train = np.concatenate(tr_y_list, axis=0)
    y_bg_train = np.concatenate(tr_ybg_list, axis=0)
    X_train_fit_raw = X_train_raw.copy()

    train_bin_before = binary_hist(y_train, clean_label=0)
    rebalance_info = {
        "applied": False,
        "before": train_bin_before,
        "after": train_bin_before,
        "extra_clean_added": 0,
        "reason": "disabled",
    }
    if BALANCE_TRAIN_FOR_STAGE1:
        X_train_raw, y_train, y_bg_train, rebalance_info = rebalance_train_clean_ratio(
            X_train_raw,
            y_train,
            y_bg_train,
            clean_label=0,
            target_clean_ratio=TARGET_CLEAN_RATIO,
            max_clean_oversample_factor=MAX_CLEAN_OVERSAMPLE_FACTOR,
            random_state=BALANCE_RANDOM_STATE,
        )

    # Test assemble
    te_parts = []
    for bg in test_domains:
        Xb = domain_cache[bg]["X"]
        yb = domain_cache[bg]["y"]
        zb = domain_cache[bg]["z"]
        if len(yb) == 0:
            continue
        te_parts.append((bg, Xb, yb, zb))

    if len(te_parts) == 0:
        raise RuntimeError(f"no test samples for holdout={holdout_bg}")

    if BALANCE_TEST_PER_DOMAIN and len(te_parts) > 1:
        min_n = min(len(p[2]) for p in te_parts)
        new_parts = []
        for bg, Xb, yb, zb in te_parts:
            Xr, yr, zr = stratified_resample_xyz(Xb, yb, zb, n_samples=min_n, replace=False)
            new_parts.append((bg, Xr, yr, zr))
        te_parts = new_parts

    te_X_list, te_y_list, te_ybg_list, te_z_list = [], [], [], []
    for bg, Xb, yb, zb in te_parts:
        te_X_list.append(Xb)
        te_y_list.append(yb)
        te_ybg_list.append(np.full(len(yb), bg_mapping[bg], dtype=np.int64))
        te_z_list.append(zb)

    X_test_raw = np.concatenate(te_X_list, axis=0)
    y_test = np.concatenate(te_y_list, axis=0)
    y_bg_test = np.concatenate(te_ybg_list, axis=0)
    z_test = np.concatenate(te_z_list, axis=0).astype(object)

    # Standardization
    scaler = StandardScaler()
    fit_base = X_train_fit_raw if SCALER_FIT_ON_UNBALANCED_TRAIN else X_train_raw
    scaler.fit(fit_base.reshape(-1, NUM_FEATURES))
    X_train = scaler.transform(X_train_raw.reshape(-1, NUM_FEATURES)).reshape(-1, SEQ_LENGTH, NUM_FEATURES).astype(np.float32)
    X_test = scaler.transform(X_test_raw.reshape(-1, NUM_FEATURES)).reshape(-1, SEQ_LENGTH, NUM_FEATURES).astype(np.float32)

    X_train, y_train, y_bg_train = shuffle(X_train, y_train, y_bg_train, random_state=RANDOM_SEED)
    X_test, y_test, y_bg_test, z_test = shuffle(X_test, y_test, y_bg_test, z_test, random_state=RANDOM_SEED)

    # Save
    fold_dir = os.path.join(OUTPUT_ROOT, f"fold_{holdout_bg}")
    tr_dir = os.path.join(fold_dir, "train_data")
    te_dir = os.path.join(fold_dir, "test_data")
    os.makedirs(tr_dir, exist_ok=True)
    os.makedirs(te_dir, exist_ok=True)

    np.save(os.path.join(tr_dir, "train_X.npy"), X_train)
    np.save(os.path.join(tr_dir, "train_y.npy"), y_train)
    np.save(os.path.join(tr_dir, "train_y_bg.npy"), y_bg_train)

    np.save(os.path.join(te_dir, "test_X.npy"), X_test)
    np.save(os.path.join(te_dir, "test_y.npy"), y_test)
    np.save(os.path.join(te_dir, "test_y_bg.npy"), y_bg_test)
    np.save(os.path.join(te_dir, "test_z.npy"), z_test)

    scaler_stats = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "var": scaler.var_.tolist(),
    }
    with open(os.path.join(fold_dir, "scaler_stats.json"), "w", encoding="utf-8") as f:
        json.dump(scaler_stats, f, indent=2, ensure_ascii=False)

    metadata = {
        "protocol": "C2",
        "exp_name": EXP_NAME,
        "feature_mode": FEATURE_MODE,
        "feature_names": FINAL_FEATURES,
        "holdout_domain": holdout_bg,
        "train_domains": train_domains,
        "test_domains": test_domains,
        "ood_domains": [holdout_bg],
        "num_bg_classes": len(bg_mapping),
        "bg_mapping": bg_mapping,
        "seq_len": SEQ_LENGTH,
        "stride": STRIDE,
        "warmup_rows": WARMUP_ROWS,
        "group_by_station": GROUP_BY_STATION,
        "strict_window_label": bool(STRICT_WINDOW_LABEL),
        "feature_clip_quantile": float(FEATURE_CLIP_QUANTILE),
        "num_features": NUM_FEATURES,
        "num_classes": 2 if BINARY_CLASSIFICATION else 7,
        "clean_label": 0,
        "label_map": {"clean": 0, "type1_or_jam": 1} if BINARY_CLASSIFICATION else LABEL_MAPPING,
        "uda_enabled": ENABLE_UDA,
        "binary_classification": BINARY_CLASSIFICATION,
        "target_jam_type": TARGET_JAM_TYPE if BINARY_CLASSIFICATION else None,
        "balance_train_for_stage1": bool(BALANCE_TRAIN_FOR_STAGE1),
        "target_clean_ratio": float(TARGET_CLEAN_RATIO),
        "max_clean_oversample_factor": float(MAX_CLEAN_OVERSAMPLE_FACTOR),
        "scaler_fit_on_unbalanced_train": bool(SCALER_FIT_ON_UNBALANCED_TRAIN),
        "train_binary_hist_before_balance": train_bin_before,
        "train_binary_hist_after_balance": rebalance_info["after"],
        "train_rebalance_info": rebalance_info,
        "cache_stats_for_holdout_domain": cache_stats.get(holdout_bg, {}),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "train_class_hist": class_hist(y_train),
        "test_class_hist": class_hist(y_test),
        "description": (
            "C2 LOBO preprocessing for binary clean-vs-type1/jam (round3 only)"
            if BINARY_CLASSIFICATION
            else "C2 LOBO preprocessing for 7-class task"
        ),
    }
    with open(os.path.join(fold_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(
        f"[*] fold_{holdout_bg} done | train={X_train.shape} | test={X_test.shape} | "
        f"train_bin_before={train_bin_before} | train_bin_after={rebalance_info['after']}"
    )


# =========================================================
# 6) Main
# =========================================================
def main():
    np.random.seed(RANDOM_SEED)

    if BINARY_CLASSIFICATION and TARGET_JAM_TYPE != 1:
        raise ValueError("For round3 clean-vs-type1/jam, TARGET_JAM_TYPE must be 1.")

    print("[*] Start C2 preprocessing")
    print(f"[*] INPUT_DIR   = {INPUT_DIR}")
    print(f"[*] INPUT_GLOB  = {INPUT_GLOB}")
    print(f"[*] OUTPUT_ROOT = {OUTPUT_ROOT}")
    print(
        f"[*] FeatureMode={FEATURE_MODE} | Features={NUM_FEATURES} | "
        f"SeqLen={SEQ_LENGTH} | Stride={STRIDE} | Warmup={WARMUP_ROWS}"
    )
    print(
        f"[*] StrictWindow={STRICT_WINDOW_LABEL} | ClipQ={FEATURE_CLIP_QUANTILE} | "
        f"BalanceTrainStage1={BALANCE_TRAIN_FOR_STAGE1} | TargetCleanRatio={TARGET_CLEAN_RATIO}"
    )
    print(f"[*] BinaryMode={BINARY_CLASSIFICATION} | TargetJamType={TARGET_JAM_TYPE if BINARY_CLASSIFICATION else 'N/A'}")

    all_files = sorted(glob.glob(os.path.join(INPUT_DIR, INPUT_GLOB)))
    if len(all_files) == 0:
        raise FileNotFoundError(f"no input files found: {INPUT_DIR}/{INPUT_GLOB}")

    all_files = [f for f in all_files if keep_file_for_task(f)]
    if len(all_files) == 0:
        raise RuntimeError("No files left after task filter (clean/type1-or-jam).")

    print(f"[*] Selected files: {len(all_files)}")
    for f in all_files:
        print(f"    - {os.path.basename(f)}")

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    domain_cache, cache_stats, file_stats = build_domain_cache(all_files)
    pd.DataFrame(file_stats).to_csv(
        os.path.join(OUTPUT_ROOT, "per_file_stats.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 100)
    print(f"{'Run C2 Folds':^100}")
    print("=" * 100)

    built_folds = []
    for holdout_bg in HOLDOUT_DOMAINS:
        if holdout_bg not in BACKGROUND_KEYS:
            print(f"[!] unknown holdout, skip: {holdout_bg}")
            continue
        run_one_fold(domain_cache, cache_stats, holdout_bg)
        built_folds.append(holdout_bg)

    root_meta = {
        "protocol": "C2",
        "exp_name": EXP_NAME,
        "feature_mode": FEATURE_MODE,
        "feature_names": FINAL_FEATURES,
        "input_dir": INPUT_DIR,
        "input_glob": INPUT_GLOB,
        "output_root": OUTPUT_ROOT,
        "domains": BACKGROUND_KEYS,
        "holdout_domains": HOLDOUT_DOMAINS,
        "num_folds_built": len(built_folds),
        "built_folds": built_folds,
        "seq_len": SEQ_LENGTH,
        "stride": STRIDE,
        "warmup_rows": WARMUP_ROWS,
        "group_by_station": GROUP_BY_STATION,
        "strict_window_label": STRICT_WINDOW_LABEL,
        "feature_clip_quantile": FEATURE_CLIP_QUANTILE,
        "binary_classification": BINARY_CLASSIFICATION,
        "num_classes": 2 if BINARY_CLASSIFICATION else 7,
        "label_map": {"clean": 0, "type1_or_jam": 1} if BINARY_CLASSIFICATION else LABEL_MAPPING,
    }
    with open(os.path.join(OUTPUT_ROOT, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(root_meta, f, indent=2, ensure_ascii=False)

    with open(os.path.join(OUTPUT_ROOT, "protocolC2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(root_meta, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 100)
    print("[*] C2 preprocessing finished.")
    print(f"[*] Output root: {OUTPUT_ROOT}")
    print(f"[*] Built folds: {len(built_folds)} -> {built_folds}")
    print("=" * 100)


if __name__ == "__main__":
    main()
