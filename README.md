# TIC-Former

[TIC-Former](https://doi.org/10.1109/JSTSP.2026.3753099)（IEEE JSTSP）用于背景流量负载变化下的跨层无线干扰识别。

> **核验范围与定位声明（仅限 TIC-Former 单模型固定配置近似重实现）**：
> 1. **固定配置重实现（第 1 条）**：原论文逐折搜索与选参日志未找回，`configs.json` 固定为 `128/4/2/256`、`epochs=60`（无 GRL warmup），`scores.csv` 明确记录 `config_mode=fixed-reconstruction`，不与原表逐折选参混称。
> 2. **独立代理协议（第 2 条）**：`A`、`B1`、`B2` 在 `scores.csv` 中单列为 `A-approx (non-equivalent split)`、`B1-proxy (positive-class-only proxy objective)`、`B2-proxy (positive-class-only proxy objective)`，不作为论文表 V、VI 等价复现。
> 3. **自采数据公开发布（第 4 条）**：`C1`/`C2` 全部 28 个 `round1` KPI CSV 已通过本仓库 [Release v1.0-data](https://github.com/CSUFUNLAB/TIC-former/releases/tag/v1.0-data) 公开发布（`data_access=public_release_v1.0-data`），支持第三方直接下载并按 `manifest.json` 核验。
> 4. **仅限单模型（第 5 条）**：`model_scope=TIC-Former single model only (no baseline retraining)`，不含任何基线模型训练与“相对最强基线提升”比较复核；**亦不含论文表 VIII 的 GPU 推理延迟（RTX 5070 Ti `3.082 ms`）与 FLOPs（`0.4679 G`）复核**（本包锁定为 CPU-only）。
> 5. **完整性与数值分离（第 6 条）**：`verify` 返回 `0` 仅表示 `integrity_status=passed`（内部哈希与预测一致性通过），不表述为“论文复现通过”；与参考值的差异单独以 `signed_gap`、`abs_gap`、`sd_gap` 报告。
> 6. **参数量与文件名元数据说明**：本版 `C1/C2` 重构模型含判别器精确为 `505,618`（`0.5056M`）参数、推理分支不含判别器精确为 `470,538`（`0.4705M`）参数（已在 `test_parameter_count_breakdown` 精确断言），与论文表 VIII `0.2723M` 存在实现结构差异，不引用论文表 VIII 复杂度与延迟数值；自采文件名中的 `pwr10dBm` 为采集目标链路配置标签（论文中干扰机发射功率固定为 `-15 dBm`），`run.py` 不将该文件名标签作为输入特征。

## 目录结构（共 6 个核心文件）

```text
├── run.py                # 统一入口：prepare / train / evaluate / verify / all / recount
├── test_review.py        # 单元测试（13 项，含公式、采样器、划分、指标与 manifest 校验）
├── manifest.json         # 48 个原始 CSV（20 公开 + 28 自采）的文件名、行数、字节数与 SHA-256
├── configs.json          # 五协议固定执行配置快照（种子 42/43/44，Stage-1 阈值 0.5）
├── requirements.txt      # 锁定依赖（Windows x64 / CPython 3.11.13 / torch==2.6.0+cpu / numpy==1.26.4）
└── README.md             # 本文档（含数据说明、方法差异与本地实测记录）
```

## 唯一受支持环境与实测记录

唯一支持环境：**Windows x64（`AMD64/x86_64`、`Windows-10-10.0.26100-SP0`）、CPython 3.11.13、`torch==2.6.0+cpu`（`cuda is None`）、`numpy==1.26.4`、CPU-only（`--device cpu`、`--workers 0`、`threads=2`）**。`run.py` 启动时强制检查上述全部条件。本地实测：

- `.\.venv\Scripts\python.exe -m pip check`：`No broken requirements found.`
- `.\.venv\Scripts\python.exe -m unittest -v test_review`：`Ran 14 tests in 5.298s OK`（含端到端 CLI 与篡改/缺失文件拦截测试）
- 实测环境与 `pip freeze` 完整快照（来自真实 `.venv` 采集）：
  ```text
  platform: Windows-10-10.0.26100-SP0 | machine: AMD64
  python: 3.11.13 | packaged by conda-forge | (main, Jun  4 2025, 14:39:58) [MSC v.1943 64 bit (AMD64)]
  torch: 2.6.0+cpu | cuda: None | numpy: 1.26.4 | workers: 0 | threads: 2
  pip check: No broken requirements found.
  pip freeze: filelock==4.7.0, fsspec==2026.9.0, Jinja2==3.1.6, MarkupSafe==3.0.4, mpmath==1.3.0, networkx==3.6.1, numpy==1.26.4, sympy==1.13.1, torch==2.6.0+cpu, typing_extensions==4.16.0
  ```

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe test_review.py
.\.venv\Scripts\python.exe run.py --list
```

## 数据取得、自采申请与切分说明

- **公开数据（A / B1 / B2，20 个 CSV）**：取自 [JamShield-Dataset](https://github.com/panitsasi/JamShield-Dataset/tree/6a44c02e5dafdefdfd628e1712335c95eb5c48b9/data) 固定提交 `6a44c02e5dafdefdfd628e1712335c95eb5c48b9` 的 `data/`（4 个 benign + 16 个 jammer CSV）。按 `station` 分组、`sample` 排序，37 维特征，窗口长 10、步长 5。`A` 与良性组按约 56%/14%/30% 切分；`B1`/`B2` 留出干扰场景/族，其余干扰 80%/20% 切分；仅源训练干扰样本分配代理域标签（良性为 `-1`）。
  ```powershell
  git -c core.autocrlf=false clone https://github.com/panitsasi/JamShield-Dataset.git ..\JamShield-Dataset
  git -C ..\JamShield-Dataset -c core.autocrlf=false checkout --detach 6a44c02e5dafdefdfd628e1712335c95eb5c48b9
  ```
- **自采数据（C1 / C2，28 个 `round1` KPI CSV）**：已随本仓库 [Release v1.0-data](https://github.com/CSUFUNLAB/TIC-former/releases/tag/v1.0-data) 公开发布（`TIC-former-round1-data.zip`，`4,173,432` 字节，SHA-256：`29a94eb5a09267a594348a19d9fed2773ba84f9aa626e3baddd53d03f9cb430b`）。可直接下载并解压：
  ```powershell
  Invoke-WebRequest -Uri "https://github.com/CSUFUNLAB/TIC-former/releases/download/v1.0-data/TIC-former-round1-data.zip" -OutFile "..\TIC-former-round1-data.zip"
  if ((Get-FileHash "..\TIC-former-round1-data.zip" -Algorithm SHA256).Hash.ToLower() -ne "29a94eb5a09267a594348a19d9fed2773ba84f9aa626e3baddd53d03f9cb430b") { throw "ZIP SHA256 mismatch" }
  Expand-Archive -Path "..\TIC-former-round1-data.zip" -DestinationPath "..\round1_data" -Force
  ```
  7 类 × 4 负载，去掉前 10 条预热后共 41,989 条原始记录、41,457 个窗口（窗长 10、步长 1，37 维特征）；`C1` 窗口数 26,421 / 6,431 / 8,101；`C2` 依次留出一档负载。CSV 表头须包含 `timestamp,label,bg_bw,round` 及 24 个基础 KPI 字段，样例如下：
  ```csv
  timestamp,label,bg_bw,round,rel_time,target_rssi_mean,target_rssi_std,target_iat_mean,target_iat_std,global_rssi_mean,global_rssi_std,target_rate_mean,target_rate_std,global_is_malformed_mean,global_is_malformed_std,target_retry_bit_mean,target_retry_bit_std,target_nav_duration_mean,target_nav_duration_std,target_pkt_count,global_nav_duration_mean,global_nav_duration_std,global_pkt_count,app_throughput_mbps,app_jitter_ms,app_lost_packets,app_total_packets,app_loss_percent
  1700000000.2,clean,10M,1,0.2,-42.5,1.2,0.004,0.001,-44.1,2.0,54.0,0.0,0.0,0.0,0.02,0.14,120.0,15.0,50,150.0,22.0,80,9.8,1.1,0,200,0.0
  ```
- **清单核验**：`run.py` 按协议所属数据集分别校验公开 20 个或自采 28 个 CSV 的行数与 SHA-256（`test_review.py` 校验 `manifest.json` 全部 48 条记录）。所有协议先切分后窗口化，仅从训练窗口估计标准化统计量。

## 方法实现与终稿差异摘要

- `run.py` 实现 `MCDA`（公式 9–17、25）、`DualBlock` 与方向掩码（公式 18–22）、门控融合（公式 23–24）、`GRL` 条件域判别（公式 26）、跨负载/跨域监督对比（公式 27）及 `DomainBalancedSampler`。
- **有意差异说明**：`ORDER_SELF` 将 `rel_time` 置于索引 0（最低位），使 PHY/MAC/APP 变量均可关注时间上下文并保持 PHY→MAC→APP 单向掩码；本版使用固定配置（无 GRL warmup），`A`/`B1`/`B2` 为重构切分与正类代理域，不作原表等价复现依据。

## 运行命令与输出结构

`train`、`evaluate`、`verify` 必须使用相同的 `--out`（默认 `runs/`），统一使用 `.\.venv\Scripts\python.exe` 执行。`train` 使用 `exist_ok=False`，重复运行前须清理旧目录（`Remove-Item -Recurse -Force runs\fresh\<协议>`）或改用新的 `--out`（如 `--out runs_v2`）；`create-manifest` 仅在全部 `evaluate` 与 `verify` 完成后首次执行：

```powershell
.\.venv\Scripts\python.exe run.py --list
.\.venv\Scripts\python.exe run.py prepare <协议> --raw <数据目录> --out runs
.\.venv\Scripts\python.exe run.py train <协议> --raw <数据目录> --out runs
.\.venv\Scripts\python.exe run.py evaluate <协议> --raw <数据目录> --out runs
.\.venv\Scripts\python.exe run.py verify <协议> --out runs
# 或一键顺序执行以上四步：
.\.venv\Scripts\python.exe run.py all <协议> --raw <数据目录> --out runs
```

`verify` 严格区分**实现完整性核验**（产物哈希、切分、训练历史、`batches.csv` 与逐样本预测一致即返回退出码 `0`）与**论文数值比较**（在 `scores.csv` 单独输出 `signed_gap`、`abs_gap`、`sd_gap`、`comparison_scope` 与 `config_mode`，并生成顶层不可变 `artifact_manifest.sha256`）。输出目录位于 `runs/fresh/<协议>/`（含 `scores.csv`、`folds.csv`、`artifact_manifest.sha256` 及 `<种子>/<折>/` 下全套文件）。

## 本地实测运行记录（非 smoke）

- **协议 A（全部 3 种子，`prepare`/`train`/`evaluate`/`verify` 退出码均为 `0`）**：`positive_F1 = 0.971751 ± 0.002286`（`seed42=0.969176`、`seed43=0.973542`、`seed44=0.972535`，`signed_gap=-0.005249`），`accuracy = 0.962214 ± 0.003339`，`precision = 0.979424 ± 0.009931`，`recall = 0.964276 ± 0.005447`，`FAR = 0.042042 ± 0.020836`，`FNR = 0.035724 ± 0.005447`。
- **协议 B2（全部 3 折 × 3 种子训练完成）**：`binary_macro_F1 = 0.867370 ± 0.014242`（`signed_gap=-0.086630`），`FAR = 0.045233 ± 0.015359`，`FNR = 0.153854 ± 0.023426`。
