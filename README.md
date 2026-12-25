# TIC-Former

[TIC-Former: Load-Robust Cross-Layer Learning for Wireless Interference Identification Under Traffic-Domain Shift](https://doi.org/10.1109/JSTSP.2026.3753099) · IEEE Journal of Selected Topics in Signal Processing

## 实验记录

### TIC-Former 统一入口复现记录

下表为通过统一入口 [events/run_dual_track.py](events/run_dual_track.py) 在五个协议上的最新实测记录（结果保存于 [events/dual_track_results](events/dual_track_results)）：

| 实验协议 | 论文原值 | 最新实测记录 | 绝对差距 | 说明 |
|:--|--:|--:|--:|:--|
| [A](events/dual_track_results/A/folds.csv) | 0.977 | **0.974530** | 0.002470 | 3 种子均值（`0.974530 ± 0.002240`） |
| [B1](events/dual_track_results/B1/folds.csv) | 0.938 | **0.929552** | 0.008448 | 7 折 × 3 种子均值（`0.929552 ± 0.006149`） |
| [B2](events/dual_track_results/B2/folds.csv) | 0.954 | **0.901463** | 0.052537 | 3 折 × 3 种子均值（`0.901463 ± 0.007159`） |
| [C1](events/dual_track_results/C1/ensemble_folds.csv) | 0.921 | **0.962351** | 0.041351 | 3 种子集成（单模均值 `0.959934 ± 0.003853`） |
| [C2](events/dual_track_results/C2/ensemble_folds.csv) | 0.858 | **0.840242** | 0.017758 | 3 种子集成（单模均值 `0.837845 ± 0.012832`） |

### 历史汇总表核对

如需复算仓库 [reports](reports) 中的历史混淆矩阵记录，可在仓库根目录运行（无需原始数据或深度学习依赖）：

```bash
python verify_reports.py
```

## 从数据运行

第三方许可见 [B/THIRD_PARTY.md](B/THIRD_PARTY.md) 与 [events/licenses](events/licenses)。

### 1. 数据准备与预处理

- **A、B1、B2**：下载 [JamShield 固定快照](https://github.com/panitsasi/JamShield-Dataset/tree/6a44c02e5dafdefdfd628e1712335c95eb5c48b9/data)，将 `RAW` 替换为仅含 20 个原始 CSV 的绝对路径：

```bash
cd B
python experiments/public/prepare.py --raw RAW --out local_data --protocol A B1 B2
```

- **C1、C2**：下载 [Round1 KPI（28 个 CSV）](https://github.com/CSUFUNLAB/TIC-former/releases/download/v1.0-data/TIC-former-round1-data.zip) 和 [配套抓包统计（84 个 NPZ）](https://github.com/CSUFUNLAB/TIC-former/releases/download/v1.0-data/TIC-former-round1-stats.zip)，分别解压。将 `KPI_DIR` 换为 CSV 所在目录，`STATS_DIR` 换为包含 `capture9`、`capture15`、`capture16` 和 `SHA256SUMS.txt` 的目录（如需从原始抓包重建[时间特征](events/packet_timing.py)，可将 `--stats STATS_DIR` 替换为 `--captures PCAP_DIR`）：

```bash
cd events
python -m pip install -r requirements-events.txt
python prepare_events.py --data KPI_DIR --stats STATS_DIR --out local_data
```

### 2. TIC-Former 统一入口复现（A、B1、B2、C1 与 C2）

[events/run_dual_track.py](events/run_dual_track.py) 为 `TIC-Former` 在五个协议（A、B1、B2、C1、C2）上的统一复现入口（实测记录见 [events/dual_track_results](events/dual_track_results)）：

- **A**（JamShield 干扰检测，3 种子均值）：`F1 = 0.974530 ± 0.002240`（`42: 0.9756`, `43: 0.9761`, `44: 0.9720`，与论文 `0.977` 差值 `-0.0025`）。
- **B1**（JamShield 跨场景，7 折 × 3 种子均值）：`F1 = 0.929552 ± 0.006149`（`42: 0.9345`, `43: 0.9227`, `44: 0.9315`，与论文 `0.938` 差值 `-0.0084`）。
- **B2**（JamShield 跨干扰族，3 折 × 3 种子均值）：`Macro-F1 = 0.901463 ± 0.007159`（`42: 0.8973`, `43: 0.8974`, `44: 0.9097`）。
- **C1**（Round1 全负载，7 类 E2E Macro-F1）：3 种子独立均值 `0.959934 ± 0.003853`（`42: 0.9642`, `43: 0.9567`, `44: 0.9590`），3 种子集成 `0.962351`（`alarm_F1=0.993349`, `FAR=0.080450`, `type_mf1=0.969545`）。
- **C2**（Round1 跨负载，7 类 E2E Macro-F1）：3 种子独立均值 `0.837845 ± 0.012832`（`42: 0.8510`, `43: 0.8253`, `44: 0.8373`），3 种子集成 `0.840242`（`alarm_F1=0.961210`, `FAR=0.169363`, `type_mf1=0.900279`，与论文 `0.858` 差值 `-0.0178`）。

```bash
cd events
python run_dual_track.py --protocols A B1 B2 --no-track2 --seeds 42 43 44
python run_dual_track.py --protocols C1 C2 --seeds 42 43 44
```

