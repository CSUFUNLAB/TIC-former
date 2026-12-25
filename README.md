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

### 历史汇总表基准（`reports/*.csv`）

下表按协议选取团队早期已有实验中的较高记录，由根目录 `python verify_reports.py` 核对：

| 实验协议 | 论文原值 | 团队最佳记录 | 绝对差距 |
|:--|--:|--:|--:|
| [A](reports/A.csv) | 0.977 | **0.973781** | 0.003219 |
| [B1](reports/B1.csv) | 0.938 | **0.931794** | 0.006206 |
| [B2](reports/B2.csv) | 0.954 | **0.904273** | 0.049727 |
| [C1](reports/C1.csv) | 0.921 | **0.952949** | 0.031949 |
| [C2](reports/C2.csv) | 0.858 | **0.841683** | 0.016317 |

- **A（表 V）**：服务器训练，干扰正类 F1。A 目录保留运行时快照，其他协议不使用这个目录的入口。
- **B1、B2（表 VI）**：历史紧凑训练，分别为跨场景正类 F1、跨干扰族二类 Macro-F1。7 折、3 折，先在种子内等权平均。沿用历史窗口化和良性划分，不与新版时间切分混用。未启用域对抗与跨域对比损失。
- **C1、C2（表 II、IV）**：分别开展全负载训练和跨负载泛化实验，均采用七类 E2E Macro-F1 评估。

A、B1、B2、C1 报告三个种子的均值；C2 报告[第一组集成](reports/C2_groups.csv)的四折均值。已有留出结果曾用于版本比较，不能当作新的盲测。

## 核对表格

在仓库根目录运行，无需原始数据或深度学习依赖：

```bash
python verify_reports.py
```

该命令从 48 行分折混淆矩阵重算主指标，核对折、种子及组合完整性。它不执行训练，也不验证原始数据或权重。

## 从数据运行

每个命令块均从仓库根目录开始，使用独立环境和全新输出目录。第三方许可见 [B/THIRD_PARTY.md](B/THIRD_PARTY.md) 与 [events/licenses](events/licenses)。

- A、B1、B2：[JamShield 固定快照](https://github.com/panitsasi/JamShield-Dataset/tree/6a44c02e5dafdefdfd628e1712335c95eb5c48b9/data)。将 RAW 换为仅含 20 个原始 CSV 的绝对路径。
- C1、C2：下载 [Round1 KPI（28 个 CSV）](https://github.com/CSUFUNLAB/TIC-former/releases/download/v1.0-data/TIC-former-round1-data.zip) 和 [配套抓包统计（84 个 NPZ）](https://github.com/CSUFUNLAB/TIC-former/releases/download/v1.0-data/TIC-former-round1-stats.zip)，分别解压。将 `KPI_DIR` 换为 CSV 所在目录，`STATS_DIR` 换为包含 `capture9`、`capture15`、`capture16` 和 `SHA256SUMS.txt` 的目录。程序按[清单](A/manifest.csv)校验 KPI。无需原始抓包；如需从配套抓包重建[时间特征](events/packet_timing.py)，可将 `--stats STATS_DIR` 替换为 `--captures PCAP_DIR`。

### A

服务器记录：Linux x86_64、RTX A6000、CPython 3.11.5、torch 2.6.0+cu124、numpy 1.24.3。A/requirements.txt 是 Windows CPU 兼容测试环境，不是 CUDA 依赖。安装对应版本后运行：

```bash
cd A
python audit.py prepare A --raw RAW --out runs --device cuda
python audit.py train A --raw RAW --out runs --device cuda
python audit.py evaluate A --raw RAW --out runs --device cuda
python audit.py create-manifest A --out runs
python audit.py verify A --out runs
```

输出在 runs/fresh/A。清单核验成功仅表示产物一致，非论文数值判定。

### B1 和 B2

历史训练：Python 3.8.20、torch 2.4.1、numpy 1.24.4，CPU。历史预处理：Python 3.10、numpy 1.26.4、pandas 2.3.3、scikit-learn 1.5.1。B/requirements.txt 是新安装选项，非旧环境锁定文件。训练默认只跑 TIC-Former，不依赖汇总表。

```bash
cd B
python experiments/public/prepare.py --raw RAW --out local_data --protocol B1 B2
python experiments/public/train.py B1 --out results/B1
python experiments/public/verify.py B1 results/B1
python experiments/public/train.py B2 --out results/B2
python experiments/public/verify.py B2 results/B2
```

### C1 和 C2

```bash
cd events
python -m pip install -r requirements-events.txt
python prepare_events.py --data KPI_DIR --stats STATS_DIR --out local_data
```

```bash
cd events
python -m pip install numpy==1.24.4 torch==2.4.1
python c2_baselines.py --input events-c1 --tic-variant both --workers 3 --threads 1 --methods tic --seeds 42 43 44 --runs fit/c1_v21
python score_v21.py fit
```

```bash
cd events
python -m pip install -r requirements-events.txt
python fit_v22.py fit/c2_v22
```

### TIC-Former 统一入口复现（A、B1、B2、C1 与 C2）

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

