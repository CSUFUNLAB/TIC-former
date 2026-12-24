import os
import re
import glob
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# =========================================================
# 1) Config (Protocol A: paper-aligned random split)
# =========================================================
RANDOM_SEED = 42

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, "jamshield")

# Feature mode:
# - raw37: all numeric KPI columns except sample/station/attack
# - mi20: 20 features reported in JamShield README
FEATURE_MODE = "raw37"

SEQ_LEN = 10
STRIDE = 5
TEST_RATIO = 0.3
WARMUP_ROWS = 0

# Keep station grouping for sequence construction (avoid cross-station windows)
GROUP_BY_STATION = True

# Training only: downsample the majority class. Keep the test distribution.
BALANCE_TRAIN_BINARY = True
BALANCE_MODE = "downsample"  # downsample / upsample (unused when BALANCE_TRAIN_BINARY=False)

# Protocol A: keep mixed windows (do NOT drop)
PURE_WINDOW_ONLY = False

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    f"Ready_Data_JamShield_ProtocolA_Binary_{FEATURE_MODE}_Seq{SEQ_LEN}"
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
    # robust to benign/begin typo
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


def standardize_with_train(X_train, X_test, eps=1e-6):
    n_features = X_train.shape[-1]
    tr2d = X_train.reshape(-1, n_features)
    mean = tr2d.mean(axis=0)
    std = tr2d.std(axis=0)
    std = np.where(std < eps, 1.0, std)

    X_train = ((X_train - mean) / std).astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)
    return X_train, X_test, mean, std


def shuffle_arrays(*arrays, random_state=42):
    if len(arrays) == 0 or len(arrays[0]) == 0:
        return arrays
    rng = np.random.default_rng(random_state)
    idx = np.arange(len(arrays[0]))
    rng.shuffle(idx)
    return tuple(a[idx] for a in arrays)


def label_distribution(y: np.ndarray) -> dict:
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


def build_sequence_samples_from_group(X, y, z, seq_len, stride, pure_window_only=False):
    """
    X: [N, F]
    y: [N]
    z: [N, K]
    """
    if len(X) < seq_len:
        return (
            np.empty((0, seq_len, X.shape[-1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, z.shape[1]), dtype=object),
            0, 0
        )

    xs, ys, zs = [], [], []
    kept, dropped = 0, 0

    for start in range(0, len(X) - seq_len + 1, stride):
        end = start + seq_len
        y_win = y[start:end]

        if pure_window_only:
            if not np.all(y_win == y_win[0]):
                dropped += 1
                continue
            y_label = int(y_win[0])
        else:
            # Protocol A: keep all windows, majority vote label
            y_label = int(np.round(np.mean(y_win)))

        xs.append(X[start:end])
        ys.append(y_label)
        zs.append(z[end - 1])
        kept += 1

    if len(xs) == 0:
        return (
            np.empty((0, seq_len, X.shape[-1]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0, z.shape[1]), dtype=object),
            kept, dropped
        )

    return np.array(xs), np.array(ys), np.array(zs, dtype=object), kept, dropped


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

    print("[*] Protocol A preprocessing: random window split (70/30)")
    print("[*] Binary task: clean(0) vs all-jamming(1)")
    print(f"[*] Input : {INPUT_DIR}")
    print(f"[*] Output: {OUTPUT_DIR}")
    print(f"[*] Files : total={len(all_files)}, clean={len(clean_files)}, jam={len(jam_files)}")
    print(f"[*] PURE_WINDOW_ONLY={PURE_WINDOW_ONLY}, BALANCE_TRAIN_BINARY={BALANCE_TRAIN_BINARY}")

    feature_names = get_feature_names()

    groups = []
    attack_consistency_issues = []
    group_stats = []

    for fpath in all_files:
        file_name = os.path.basename(fpath)
        df = pd.read_csv(fpath)
        df = safe_numeric_fill(df)

        if WARMUP_ROWS > 0:
            df = df.iloc[WARMUP_ROWS:].reset_index(drop=True)

        if len(df) == 0:
            continue

        # For Protocol A, labels come from attack column if exists (paper-style binary attack indicator)
        if "attack" in df.columns:
            attack_col = pd.to_numeric(df["attack"], errors="coerce").fillna(0).astype(np.int64).values
            attack_col = np.clip(attack_col, 0, 1)
        else:
            # fallback to file-level
            attack_col = np.zeros(len(df), dtype=np.int64) if is_clean_file(fpath) else np.ones(len(df), dtype=np.int64)

        file_level_label = 0 if is_clean_file(fpath) else 1
        mismatch = int(np.sum(attack_col != file_level_label))
        if mismatch > 0:
            attack_consistency_issues.append({
                "file": file_name,
                "mismatch_rows": mismatch,
                "rows": int(len(df))
            })

        if GROUP_BY_STATION and "station" in df.columns:
            grouped = list(df.groupby("station", sort=False))
        else:
            grouped = [("all_station", df)]

        for station, sub_df in grouped:
            sub_df = sub_df.sort_values("sample") if "sample" in sub_df.columns else sub_df
            sub_df = sub_df.reset_index(drop=True)
            if len(sub_df) < SEQ_LEN:
                continue

            sub_df = ensure_features(sub_df, feature_names)
            X = sub_df[feature_names].values.astype(np.float32)

            if "attack" in sub_df.columns:
                y = pd.to_numeric(sub_df["attack"], errors="coerce").fillna(0).astype(np.int64).values
                y = np.clip(y, 0, 1)
            else:
                y = np.full(len(sub_df), file_level_label, dtype=np.int64)

            z = np.empty((len(sub_df), 4), dtype=object)
            z[:, 0] = file_name
            z[:, 1] = str(station)
            z[:, 2] = parse_jammer_family(fpath)
            z[:, 3] = parse_scenario(fpath)

            group_id = f"{file_name}__station_{station}"

            groups.append({
                "group_id": group_id,
                "file_name": file_name,
                "station": str(station),
                "X": X,
                "y": y,
                "z": z,
                "group_binary_label": int(np.round(np.mean(y)))
            })

            group_stats.append({
                "group_id": group_id,
                "file": file_name,
                "station": str(station),
                "rows": int(len(sub_df)),
                "attack_ratio": float(np.mean(y)),
            })

    if len(groups) == 0:
        raise RuntimeError("No valid groups built.")

    # -----------------------------------------------------
    # Build all windows first, then random stratified split (Protocol A)
    # -----------------------------------------------------
    all_X_list, all_y_list, all_z_list = [], [], []
    total_kept = 0
    total_dropped = 0

    for g in groups:
        xs, ys, zs, kept, dropped = build_sequence_samples_from_group(
            g["X"], g["y"], g["z"],
            seq_len=SEQ_LEN,
            stride=STRIDE,
            pure_window_only=PURE_WINDOW_ONLY
        )
        total_kept += kept
        total_dropped += dropped
        if len(xs) > 0:
            all_X_list.append(xs)
            all_y_list.append(ys)
            all_z_list.append(zs)

    if len(all_X_list) == 0:
        raise RuntimeError("No sequence samples built. Check PURE_WINDOW_ONLY or data length.")

    X_all = np.concatenate(all_X_list, axis=0)
    y_all = np.concatenate(all_y_list, axis=0)
    z_all = np.concatenate(all_z_list, axis=0)

    print(f"[*] Sequence windows kept   : {total_kept}")
    print(f"[*] Sequence windows dropped: {total_dropped}")
    print(f"[*] All label dist          : {label_distribution(y_all)}")

    idx = np.arange(len(X_all))
    strat = y_all if len(np.unique(y_all)) > 1 else None
    train_idx, test_idx = train_test_split(
        idx,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=strat
    )

    X_train = X_all[train_idx]
    y_train = y_all[train_idx]
    z_train = z_all[train_idx]

    X_test = X_all[test_idx]
    y_test = y_all[test_idx]
    z_test = z_all[test_idx]

    print("\n[*] Train label dist before balance:", label_distribution(y_train))
    if BALANCE_TRAIN_BINARY:
        X_train, y_train, z_train = balance_binary_train(
            X_train, y_train, z_train,
            mode=BALANCE_MODE,
            random_state=RANDOM_SEED
        )
    print("[*] Train label dist after balance :", label_distribution(y_train))
    print("[*] Test  label dist               :", label_distribution(y_test))

    y_bg_train = np.zeros(len(y_train), dtype=np.int64)
    y_bg_test = np.zeros(len(y_test), dtype=np.int64)

    X_train, X_test, scaler_mean, scaler_std = standardize_with_train(X_train, X_test)

    X_train, y_train, y_bg_train, z_train = shuffle_arrays(
        X_train, y_train, y_bg_train, z_train, random_state=RANDOM_SEED
    )
    X_test, y_test, y_bg_test, z_test = shuffle_arrays(
        X_test, y_test, y_bg_test, z_test, random_state=RANDOM_SEED
    )

    train_dir = os.path.join(OUTPUT_DIR, "train_data")
    test_dir = os.path.join(OUTPUT_DIR, "test_data")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    np.save(os.path.join(train_dir, "train_X.npy"), X_train)
    np.save(os.path.join(train_dir, "train_y.npy"), y_train)
    np.save(os.path.join(train_dir, "train_y_bg.npy"), y_bg_train)
    np.save(os.path.join(train_dir, "train_z.npy"), z_train.astype(str), allow_pickle=False)

    np.save(os.path.join(test_dir, "test_X.npy"), X_test)
    np.save(os.path.join(test_dir, "test_y.npy"), y_test)
    np.save(os.path.join(test_dir, "test_y_bg.npy"), y_bg_test)
    np.save(os.path.join(test_dir, "test_z.npy"), z_test.astype(str), allow_pickle=False)

    metadata = {
        "protocol": "A",
        "task": "binary_clean_vs_all_jamming_random_window_split",
        "input_dir": INPUT_DIR,
        "feature_mode": FEATURE_MODE,
        "feature_names": feature_names,
        "seq_len": SEQ_LEN,
        "stride": STRIDE,
        "test_ratio": TEST_RATIO,
        "group_by_station_for_windowing": GROUP_BY_STATION,
        "pure_window_only": PURE_WINDOW_ONLY,
        "balance_train_binary": BALANCE_TRAIN_BINARY,
        "num_features": int(X_train.shape[-1]),
        "num_classes": 2,
        "num_bg_classes": 1,
        "label_map": {"clean": 0, "all_jamming": 1},
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "train_label_dist": label_distribution(y_train),
        "test_label_dist": label_distribution(y_test),
        "attack_consistency_issues": attack_consistency_issues,
        "scaler": {
            "type": "standard(train-only)",
            "mean": scaler_mean.tolist(),
            "std": scaler_std.tolist(),
        },
        "num_groups_used_for_windowing": len(groups),
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    pd.DataFrame(group_stats).to_csv(
        os.path.join(OUTPUT_DIR, "per_group_stats.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 100)
    print("Preprocessing done: Protocol A (random window split)")
    print("Output:", OUTPUT_DIR)
    print("train_X:", X_train.shape)
    print("test_X :", X_test.shape)
    print("train label dist:", label_distribution(y_train))
    print("test label dist :", label_distribution(y_test))
    if attack_consistency_issues:
        print("[!] Attack/file-level mismatch found in:")
        for x in attack_consistency_issues:
            print("   ", x)
    else:
        print("[*] Attack column consistency check passed")


if __name__ == "__main__":
    main()
