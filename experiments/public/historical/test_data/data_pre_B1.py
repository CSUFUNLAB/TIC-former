import os
import re
import glob
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# =========================================================
# 1) Config (Protocol B1: Global Cross-Scenario LODO)
# =========================================================
RANDOM_SEED = 42

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, "jamshield")

# raw37 / mi20
FEATURE_MODE = "mi20"

SEQ_LEN = 10
STRIDE = 5
WARMUP_ROWS = 0
GROUP_BY_STATION = True

# 从训练集(已去掉holdout场景)中再切val
VAL_RATIO_IN_TRAIN = 0.2

# 每个fold里，clean窗口拿多少做test（其余进train/val）
BENIGN_TEST_RATIO = 0.3

# 训练集是否做二分类平衡
BALANCE_TRAIN_BINARY = False
BALANCE_MODE = "downsample"  # downsample / upsample

# 是否只保留纯窗口（B1通常保持False）
PURE_WINDOW_ONLY = False

# B1留一域：为空则自动发现全部jamming场景逐个留出
HOLDOUT_SCENARIOS = []  # e.g. ["10db", "20db"]

# 是否在训练jamming里排除unknown场景
EXCLUDE_UNKNOWN_JAM_IN_TRAIN = True

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    f"Ready_Data_JamShield_ProtocolB1_Binary_{FEATURE_MODE}_Seq{SEQ_LEN}"
)


# =========================================================
# 2) Feature definitions
# =========================================================
RAW37_FEATURES = [
    "tx_total_pkts",
    "tx_total_bytes",
    "tx_ucast_pkts",
    "tx_ucast_bytes",
    "tx_mcast_bcast_pkts",
    "tx_mcast_bcast_bytes",
    "tx_failures",
    "rx_data_pkts",
    "rx_data_bytes",
    "rx_ucast_pkts",
    "rx_ucast_bytes",
    "rx_mcast_bcast_pkts",
    "rx_mcast_bcast_bytes",
    "rx_decrypt_succeeds",
    "tx_data_pkts_retried",
    "tx_total_pkts_sent",
    "tx_pkts_retries",
    "tx_pkts_retry_exhausted",
    "rx_total_pkts_retried",
    "rate_last_tx_pkt_min",
    "rate_last_tx_pkt_max",
    "per_antenna_rssi_last_rx_data_frame_1",
    "per_antenna_rssi_last_rx_data_frame_2",
    "per_antenna_rssi_last_rx_data_frame_3",
    "per_antenna_rssi_last_rx_data_frame_4",
    "per_antenna_avg_rssi_rx_data_frames_1",
    "per_antenna_avg_rssi_rx_data_frames_2",
    "per_antenna_avg_rssi_rx_data_frames_3",
    "per_antenna_avg_rssi_rx_data_frames_4",
    "per_antenna_noise_floor_1",
    "per_antenna_noise_floor_2",
    "per_antenna_noise_floor_3",
    "per_antenna_noise_floor_4",
    "sinr_per_antenna_1",
    "sinr_per_antenna_2",
    "sinr_per_antenna_3",
    "sinr_per_antenna_4",
]

MI20_FEATURES = [
    "tx_total_pkts",
    "tx_total_bytes",
    "tx_ucast_pkts",
    "tx_ucast_bytes",
    "tx_failures",
    "rx_data_pkts",
    "rx_ucast_pkts",
    "rx_data_bytes",
    "tx_data_pkts_retried",
    "tx_total_pkts_sent",
    "tx_pkts_retries",
    "tx_pkts_retry_exhausted",
    "rate_last_tx_pkt_min",
    "rate_last_tx_pkt_max",
    "per_antenna_rssi_last_rx_data_frame_1",
    "per_antenna_rssi_last_rx_data_frame_2",
    "per_antenna_avg_rssi_rx_data_frames_1",
    "per_antenna_avg_rssi_rx_data_frames_2",
    "sinr_per_antenna_1",
    "per_antenna_noise_floor_1",
]


# =========================================================
# 3) Utils
# =========================================================
def safe_numeric_fill(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df[num_cols] = df[num_cols].fillna(0.0)
    return df


def is_clean_file(path: str) -> bool:
    name = os.path.basename(path).lower()
    return name.startswith("data_benign") or name.startswith("data_begin")


def parse_jammer_family(path: str) -> str:
    name = os.path.basename(path).lower().replace(".csv", "")
    if is_clean_file(path):
        return "benign"
    m = re.match(r"^(constant|random|reactive)_jammer_", name)
    if m:
        return m.group(1)
    return "unknown"


def parse_scenario(path: str) -> str:
    name = os.path.basename(path).lower().replace(".csv", "")
    if is_clean_file(path):
        return "benign"
    tokens = ["additional_end_devices", "dynamic_gain", "10db", "20db", "25db", "nlos", "los"]
    for t in tokens:
        if name.endswith("_" + t):
            return t
    return "unknown"


def get_feature_names() -> list:
    if FEATURE_MODE == "raw37":
        return RAW37_FEATURES
    if FEATURE_MODE == "mi20":
        return MI20_FEATURES
    raise ValueError(f"Unsupported FEATURE_MODE: {FEATURE_MODE}")


def ensure_features(df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    df = df.copy()
    for c in feature_names:
        if c not in df.columns:
            df[c] = 0.0
    return df


def empty_xyz(n_features: int):
    return (
        np.empty((0, SEQ_LEN, n_features), dtype=np.float32),
        np.empty((0,), dtype=np.int64),
        np.empty((0, 4), dtype=object),
    )


def build_sequence_samples_from_group(X, z, label: int, seq_len: int, stride: int, pure_window_only=False):
    if len(X) < seq_len:
        return (
            np.empty((0, seq_len, X.shape[-1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, z.shape[1]), dtype=object),
            0,
            0,
        )

    xs, ys, zs = [], [], []
    kept, dropped = 0, 0

    for start in range(0, len(X) - seq_len + 1, stride):
        end = start + seq_len

        if pure_window_only:
            # 这里label是常量，pure_window_only对结果无影响，仅保留兼容参数
            pass

        xs.append(X[start:end])
        ys.append(label)
        zs.append(z[end - 1])
        kept += 1

    if len(xs) == 0:
        return (
            np.empty((0, seq_len, X.shape[-1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, z.shape[1]), dtype=object),
            kept,
            dropped,
        )

    return np.array(xs), np.array(ys), np.array(zs, dtype=object), kept, dropped


def concat_triplets(triplets, n_features):
    if len(triplets) == 0:
        return empty_xyz(n_features)
    X = np.concatenate([t[0] for t in triplets], axis=0)
    y = np.concatenate([t[1] for t in triplets], axis=0)
    z = np.concatenate([t[2] for t in triplets], axis=0)
    return X, y, z


def combine_xyz(a, b, n_features):
    Xa, ya, za = a
    Xb, yb, zb = b

    if len(Xa) == 0:
        return Xb, yb, zb
    if len(Xb) == 0:
        return Xa, ya, za

    return (
        np.concatenate([Xa, Xb], axis=0),
        np.concatenate([ya, yb], axis=0),
        np.concatenate([za, zb], axis=0),
    )


def split_xyz_by_ratio(X, y, z, test_ratio, random_state):
    n = len(X)
    if n == 0:
        return (X, y, z), (X.copy(), y.copy(), z.copy())

    if n == 1:
        # 只有1条时放进train端
        return (X, y, z), empty_xyz(X.shape[-1])

    test_ratio = float(test_ratio)
    test_ratio = min(max(test_ratio, 0.0), 1.0)

    if test_ratio <= 0:
        return (X, y, z), empty_xyz(X.shape[-1])
    if test_ratio >= 1:
        return empty_xyz(X.shape[-1]), (X, y, z)

    rng = np.random.default_rng(random_state)
    idx = np.arange(n)
    rng.shuffle(idx)

    n_test = int(round(n * test_ratio))
    n_test = max(1, min(n - 1, n_test))

    te_idx = idx[:n_test]
    tr_idx = idx[n_test:]

    return (
        (X[tr_idx], y[tr_idx], z[tr_idx]),
        (X[te_idx], y[te_idx], z[te_idx]),
    )


def split_train_val_stratified(X, y, z, val_ratio, seed, n_features):
    if len(X) == 0:
        return empty_xyz(n_features), empty_xyz(n_features)

    if len(X) == 1 or val_ratio <= 0:
        return (X, y, z), empty_xyz(n_features)

    val_ratio = min(max(float(val_ratio), 1e-6), 0.99)
    strat = y if len(np.unique(y)) > 1 else None

    idx = np.arange(len(X))
    try:
        tr_idx, va_idx = train_test_split(
            idx,
            test_size=val_ratio,
            random_state=seed,
            stratify=strat,
        )
    except ValueError:
        tr_idx, va_idx = train_test_split(
            idx,
            test_size=val_ratio,
            random_state=seed,
            stratify=None,
        )

    if len(tr_idx) == 0:
        return empty_xyz(n_features), (X[va_idx], y[va_idx], z[va_idx])
    if len(va_idx) == 0:
        return (X[tr_idx], y[tr_idx], z[tr_idx]), empty_xyz(n_features)

    return (
        (X[tr_idx], y[tr_idx], z[tr_idx]),
        (X[va_idx], y[va_idx], z[va_idx]),
    )


def standardize_with_train(X_train, X_val, X_test, eps=1e-6):
    n_features = X_train.shape[-1]
    tr2d = X_train.reshape(-1, n_features)
    mean = tr2d.mean(axis=0)
    std = tr2d.std(axis=0)
    std = np.where(std < eps, 1.0, std)

    X_train = ((X_train - mean) / std).astype(np.float32)
    X_val = ((X_val - mean) / std).astype(np.float32) if len(X_val) > 0 else X_val.astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)
    return X_train, X_val, X_test, mean, std


def shuffle_arrays(*arrays, random_state=42):
    if len(arrays) == 0 or len(arrays[0]) == 0:
        return arrays
    rng = np.random.default_rng(random_state)
    idx = np.arange(len(arrays[0]))
    rng.shuffle(idx)
    return tuple(a[idx] for a in arrays)


def label_distribution(y: np.ndarray) -> dict:
    if len(y) == 0:
        return {}
    uniq, cnt = np.unique(y, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(uniq.tolist(), cnt.tolist())}


def balance_binary_train(X, y, z, mode="downsample", random_state=42):
    idx_clean = np.where(y == 0)[0]
    idx_jam = np.where(y == 1)[0]

    if len(idx_clean) == 0 or len(idx_jam) == 0:
        return X, y, z

    rng = np.random.default_rng(random_state)
    if mode == "downsample":
        n = min(len(idx_clean), len(idx_jam))
        s0 = rng.choice(idx_clean, size=n, replace=False)
        s1 = rng.choice(idx_jam, size=n, replace=False)
    elif mode == "upsample":
        n = max(len(idx_clean), len(idx_jam))
        s0 = rng.choice(idx_clean, size=n, replace=True)
        s1 = rng.choice(idx_jam, size=n, replace=True)
    else:
        raise ValueError(f"Unsupported BALANCE_MODE: {mode}")

    idx = np.concatenate([s0, s1])
    rng.shuffle(idx)
    return X[idx], y[idx], z[idx]


def safe_name(x: str) -> str:
    return str(x).replace("/", "_").replace("\\", "_").replace(" ", "_")


# =========================================================
# 4) Main
# =========================================================
def main():
    np.random.seed(RANDOM_SEED)

    all_files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.csv")))
    if not all_files:
        raise FileNotFoundError(f"No csv found in {INPUT_DIR}")

    clean_files = [f for f in all_files if is_clean_file(f)]
    jam_files = [f for f in all_files if not is_clean_file(f)]
    if len(clean_files) == 0 or len(jam_files) == 0:
        raise RuntimeError("Need both clean files and jamming files for binary task.")

    print("[*] Protocol B1 preprocessing: global cross-scenario LODO")
    print("[*] Binary task: clean(0) vs all-jamming(1)")
    print(f"[*] Input : {INPUT_DIR}")
    print(f"[*] Output: {OUTPUT_DIR}")
    print(f"[*] Files : total={len(all_files)}, clean={len(clean_files)}, jam={len(jam_files)}")

    feature_names = get_feature_names()
    n_features = len(feature_names)

    clean_triplets = []
    jam_triplets_by_scenario = {}
    attack_consistency_issues = []
    group_stats = []

    # 1) 读取并按group切窗（group=file+station，防止跨station拼窗）
    for fpath in all_files:
        file_name = os.path.basename(fpath)
        scenario = parse_scenario(fpath)
        family = parse_jammer_family(fpath)
        file_label = 0 if is_clean_file(fpath) else 1

        df = pd.read_csv(fpath)
        df = safe_numeric_fill(df)

        if WARMUP_ROWS > 0:
            df = df.iloc[WARMUP_ROWS:].reset_index(drop=True)
        if len(df) == 0:
            continue

        # 仅做一致性检查，不作为标签来源
        if "attack" in df.columns:
            attack_col = pd.to_numeric(df["attack"], errors="coerce").fillna(0).astype(np.int64).values
            attack_col = np.clip(attack_col, 0, 1)
            mismatch = int(np.sum(attack_col != file_label))
            if mismatch > 0:
                attack_consistency_issues.append({
                    "file": file_name,
                    "mismatch_rows": mismatch,
                    "rows": int(len(df)),
                })

        if GROUP_BY_STATION and "station" in df.columns:
            grouped = list(df.groupby("station", sort=False))
        else:
            grouped = [("merged_no_group", df)]

        for station, sub_df in grouped:
            sub_df = sub_df.sort_values("sample") if "sample" in sub_df.columns else sub_df
            sub_df = sub_df.reset_index(drop=True)
            if len(sub_df) < SEQ_LEN:
                continue

            sub_df = ensure_features(sub_df, feature_names)
            X_rows = sub_df[feature_names].values.astype(np.float32)

            z_rows = np.empty((len(sub_df), 4), dtype=object)
            z_rows[:, 0] = file_name
            z_rows[:, 1] = str(station)
            z_rows[:, 2] = family
            z_rows[:, 3] = scenario

            xs, ys, zs, kept, dropped = build_sequence_samples_from_group(
                X_rows, z_rows, label=file_label, seq_len=SEQ_LEN, stride=STRIDE, pure_window_only=PURE_WINDOW_ONLY
            )
            if len(xs) == 0:
                continue

            group_stats.append({
                "file": file_name,
                "station": str(station),
                "scenario": scenario,
                "family": family,
                "label": int(file_label),
                "rows": int(len(sub_df)),
                "windows": int(len(xs)),
            })

            if file_label == 0:
                clean_triplets.append((xs, ys, zs))
            else:
                jam_triplets_by_scenario.setdefault(scenario, []).append((xs, ys, zs))

    if len(clean_triplets) == 0:
        raise RuntimeError("No clean windows generated.")
    if len(jam_triplets_by_scenario) == 0:
        raise RuntimeError("No jam windows generated.")

    X_clean_all, y_clean_all, z_clean_all = concat_triplets(clean_triplets, n_features=n_features)

    discovered_holdouts = sorted([s for s in jam_triplets_by_scenario.keys() if s not in {"unknown", "benign"}])
    holdout_scenarios = HOLDOUT_SCENARIOS if len(HOLDOUT_SCENARIOS) > 0 else discovered_holdouts

    if len(holdout_scenarios) == 0:
        raise RuntimeError("No holdout scenarios found.")

    print(f"[*] Holdout scenarios: {holdout_scenarios}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pd.DataFrame(group_stats).to_csv(
        os.path.join(OUTPUT_DIR, "per_group_stats.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    fold_summaries = []

    # 2) 逐场景做LODO
    for fi, holdout in enumerate(holdout_scenarios):
        fold_seed = RANDOM_SEED + fi * 97

        # jam test = holdout场景
        jam_test_triplets = jam_triplets_by_scenario.get(holdout, [])
        if len(jam_test_triplets) == 0:
            print(f"[Warning] Fold {holdout}: no jam windows in holdout scenario, skip.")
            continue

        # jam train = 其他场景
        jam_train_triplets = []
        for sc, trips in jam_triplets_by_scenario.items():
            if sc == holdout:
                continue
            if EXCLUDE_UNKNOWN_JAM_IN_TRAIN and sc == "unknown":
                continue
            jam_train_triplets.extend(trips)

        X_jam_train, y_jam_train, z_jam_train = concat_triplets(jam_train_triplets, n_features)
        X_jam_test, y_jam_test, z_jam_test = concat_triplets(jam_test_triplets, n_features)

        if len(X_jam_train) == 0:
            print(f"[Warning] Fold {holdout}: empty jam train windows, skip.")
            continue

        # clean按窗口随机分出一部分给test（保证每个fold都有clean test）
        (X_clean_trainval, y_clean_trainval, z_clean_trainval), (X_clean_test, y_clean_test, z_clean_test) = split_xyz_by_ratio(
            X_clean_all, y_clean_all, z_clean_all, test_ratio=BENIGN_TEST_RATIO, random_state=fold_seed
        )

        trainval_xyz = combine_xyz(
            (X_jam_train, y_jam_train, z_jam_train),
            (X_clean_trainval, y_clean_trainval, z_clean_trainval),
            n_features=n_features
        )
        test_xyz = combine_xyz(
            (X_jam_test, y_jam_test, z_jam_test),
            (X_clean_test, y_clean_test, z_clean_test),
            n_features=n_features
        )

        X_trainval, y_trainval, z_trainval = trainval_xyz
        X_test, y_test, z_test = test_xyz

        if len(X_trainval) == 0 or len(X_test) == 0:
            print(f"[Warning] Fold {holdout}: empty trainval/test, skip.")
            continue

        # train/val split (只在训练域内切)
        (X_train, y_train, z_train), (X_val, y_val, z_val) = split_train_val_stratified(
            X_trainval, y_trainval, z_trainval,
            val_ratio=VAL_RATIO_IN_TRAIN,
            seed=fold_seed,
            n_features=n_features
        )

        if len(X_train) == 0:
            print(f"[Warning] Fold {holdout}: empty train after val split, skip.")
            continue

        print("\n" + "=" * 100)
        print(f"[*] Fold holdout={holdout}")
        print(f"[*] train before balance: {label_distribution(y_train)}")
        print(f"[*] val distribution    : {label_distribution(y_val)}")
        print(f"[*] test distribution   : {label_distribution(y_test)}")

        if BALANCE_TRAIN_BINARY:
            X_train, y_train, z_train = balance_binary_train(
                X_train, y_train, z_train,
                mode=BALANCE_MODE,
                random_state=fold_seed
            )
            print(f"[*] train after balance : {label_distribution(y_train)}")

        # y_bg
        y_bg_train = np.zeros(len(y_train), dtype=np.int64)
        y_bg_val = np.zeros(len(y_val), dtype=np.int64)
        y_bg_test = np.zeros(len(y_test), dtype=np.int64)

        # train-only标准化
        X_train, X_val, X_test, scaler_mean, scaler_std = standardize_with_train(X_train, X_val, X_test)

        # shuffle
        X_train, y_train, y_bg_train, z_train = shuffle_arrays(
            X_train, y_train, y_bg_train, z_train, random_state=fold_seed
        )
        X_val, y_val, y_bg_val, z_val = shuffle_arrays(
            X_val, y_val, y_bg_val, z_val, random_state=fold_seed
        )
        X_test, y_test, y_bg_test, z_test = shuffle_arrays(
            X_test, y_test, y_bg_test, z_test, random_state=fold_seed
        )

        # 3) 保存该fold
        fold_name = f"fold_{safe_name(holdout)}"
        fold_root = os.path.join(OUTPUT_DIR, fold_name)
        train_dir = os.path.join(fold_root, "train_data")
        val_dir = os.path.join(fold_root, "val_data")
        test_dir = os.path.join(fold_root, "test_data")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)

        np.save(os.path.join(train_dir, "train_X.npy"), X_train)
        np.save(os.path.join(train_dir, "train_y.npy"), y_train)
        np.save(os.path.join(train_dir, "train_y_bg.npy"), y_bg_train)
        np.save(os.path.join(train_dir, "train_z.npy"), z_train.astype(str), allow_pickle=False)

        np.save(os.path.join(val_dir, "val_X.npy"), X_val)
        np.save(os.path.join(val_dir, "val_y.npy"), y_val)
        np.save(os.path.join(val_dir, "val_y_bg.npy"), y_bg_val)
        np.save(os.path.join(val_dir, "val_z.npy"), z_val.astype(str), allow_pickle=False)

        np.save(os.path.join(test_dir, "test_X.npy"), X_test)
        np.save(os.path.join(test_dir, "test_y.npy"), y_test)
        np.save(os.path.join(test_dir, "test_y_bg.npy"), y_bg_test)
        np.save(os.path.join(test_dir, "test_z.npy"), z_test.astype(str), allow_pickle=False)

        train_scenarios = sorted(list(set([str(x).lower() for x in z_train[:, 3]])))
        test_scenarios = sorted(list(set([str(x).lower() for x in z_test[:, 3]])))

        fold_meta = {
            "protocol": "B1",
            "task": "binary_clean_vs_all_jamming_global_cross_scenario_lodo",
            "input_dir": INPUT_DIR,
            "feature_mode": FEATURE_MODE,
            "feature_names": feature_names,
            "seq_len": SEQ_LEN,
            "stride": STRIDE,
            "group_by_station_for_windowing": GROUP_BY_STATION,
            "pure_window_only": PURE_WINDOW_ONLY,
            "balance_train_binary": BALANCE_TRAIN_BINARY,
            "balance_mode": BALANCE_MODE,
            "benign_test_ratio": BENIGN_TEST_RATIO,
            "val_ratio_in_train": VAL_RATIO_IN_TRAIN,
            "exclude_unknown_jam_in_train": EXCLUDE_UNKNOWN_JAM_IN_TRAIN,
            "num_features": int(X_train.shape[-1]),
            "num_classes": 2,
            "num_bg_classes": 1,
            "label_map": {"clean": 0, "all_jamming": 1},
            "holdout_scenario": holdout,
            "train_domains": train_scenarios,   # 给训练器seen/unseen判断用
            "ood_domains": [holdout],
            "train_scenarios": train_scenarios,
            "test_scenarios": test_scenarios,
            "train_shape": list(X_train.shape),
            "val_shape": list(X_val.shape),
            "test_shape": list(X_test.shape),
            "train_label_dist": label_distribution(y_train),
            "val_label_dist": label_distribution(y_val),
            "test_label_dist": label_distribution(y_test),
            "attack_consistency_issues": attack_consistency_issues,
            "scaler": {
                "type": "standard(train-only)",
                "mean": scaler_mean.tolist(),
                "std": scaler_std.tolist(),
            },
        }

        with open(os.path.join(fold_root, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(fold_meta, f, indent=4, ensure_ascii=False)

        fold_summaries.append({
            "fold": holdout,
            "train_shape": list(X_train.shape),
            "val_shape": list(X_val.shape),
            "test_shape": list(X_test.shape),
            "train_label_dist": label_distribution(y_train),
            "val_label_dist": label_distribution(y_val),
            "test_label_dist": label_distribution(y_test),
        })

    # 4) 全局summary
    summary = {
        "protocol": "B1",
        "description": "Global cross-scenario LODO for binary clean-vs-jam",
        "input_dir": INPUT_DIR,
        "output_dir": OUTPUT_DIR,
        "feature_mode": FEATURE_MODE,
        "seq_len": SEQ_LEN,
        "stride": STRIDE,
        "holdout_scenarios": holdout_scenarios,
        "num_folds_built": len(fold_summaries),
        "fold_summaries": fold_summaries,
    }

    with open(os.path.join(OUTPUT_DIR, "protocolB1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 100)
    print("Protocol B1 preprocessing done.")
    print("Output:", OUTPUT_DIR)
    print("Built folds:", len(fold_summaries))
    for fs in fold_summaries:
        print(
            f"  - fold={fs['fold']} | train={tuple(fs['train_shape'])}, "
            f"val={tuple(fs['val_shape'])}, test={tuple(fs['test_shape'])} | "
            f"train_dist={fs['train_label_dist']} test_dist={fs['test_label_dist']}"
        )


if __name__ == "__main__":
    main()
