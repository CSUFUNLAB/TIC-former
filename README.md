# TIC-Former

[TIC-Former: Load-Robust Cross-Layer Learning for Wireless Interference Identification Under Traffic-Domain Shift](https://doi.org/10.1109/JSTSP.2026.3753099) · IEEE JSTSP

## 实验记录

下表为通过统一入口 [events/run_dual_track.py](events/run_dual_track.py) 在五个协议上的最新实测记录：

| 协议 | 论文原值 | 最新实测记录 | 绝对差距 | 说明 |
|:--|--:|--:|--:|:--|
| A | 0.977 | **0.974530** | 0.002470 | 3 种子均值（`0.974530 ± 0.002240`） |
| B1 | 0.938 | **0.929552** | 0.008448 | 7 折 × 3 种子均值（`0.929552 ± 0.006149`） |
| B2 | 0.954 | **0.901463** | 0.052537 | 3 折 × 3 种子均值（`0.901463 ± 0.007159`） |
| C1 | 0.921 | **0.962351** | 0.041351 | 3 种子集成（单模均值 `0.959934 ± 0.003853`） |
| C2 | 0.858 | **0.840242** | 0.017758 | 3 种子集成（单模均值 `0.837845 ± 0.012832`） |

## 历史汇总表核对

```bash
python verify_reports.py
```

## 从数据运行

### 1. 数据准备与预处理

- **A、B1、B2**：下载 [JamShield 固定快照](https://github.com/panitsasi/JamShield-Dataset/tree/6a44c02e5dafdefdfd628e1712335c95eb5c48b9/data)，将 `RAW` 替换为 20 个原始 CSV 所在目录：

```bash
cd B
python experiments/public/prepare.py --raw RAW --out local_data --protocol A B1 B2
```

- **C1、C2**：下载 [Round1 KPI（28 个 CSV）](https://github.com/CSUFUNLAB/TIC-former/releases/download/v1.0-data/TIC-former-round1-data.zip) 与 [配套抓包统计（84 个 NPZ）](https://github.com/CSUFUNLAB/TIC-former/releases/download/v1.0-data/TIC-former-round1-stats.zip)，解压至 `KPI_DIR` 与 `STATS_DIR`：

```bash
cd events
python -m pip install -r requirements-events.txt
python prepare_events.py --data KPI_DIR --stats STATS_DIR --out local_data
```

### 2. TIC-Former 统一入口运行

```bash
cd events
python run_dual_track.py --protocols A B1 B2 --no-packet-features --seeds 42 43 44
python run_dual_track.py --protocols C1 C2 --seeds 42 43 44
```

可通过 `--no-packet-features`（或代码中 `USE_PACKET_FEATURES`）开关控制是否启用抓包统计特征分支。
