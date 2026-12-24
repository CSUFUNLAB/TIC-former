# TIC-Former

[TIC-Former](https://doi.org/10.1109/JSTSP.2026.3753099)（IEEE JSTSP）用于背景流量负载变化下的跨层无线干扰识别。

> **定位声明（独立近似重实现 / 替代实验）**：本仓库为依据论文终稿公式重建的可核验实现，**不宣称等价复现表 II、IV、V、VI 原表结果**（原论文逐折选参日志及 `A`/`B1`/`B2` 原始公开划分未找回；`A`/`B1`/`B2` 使用重构时间切分与代理域，不含全表基线重训）。

## 目录结构

```text
├── run.py                # 统一入口：prepare / train / evaluate / verify / all / recount
├── test_review.py        # 单元测试（12 项）
├── configs.json          # 五协议固定配置（128/4/2/256、60轮、种子42/43/44）
├── paper_config.json     # 论文第 V-B 节搜索范围
├── manifest.csv          # 48 个原始 CSV 的文件名、行数、字节数与 SHA-256
├── features.csv          # 两套 37 维 KPI 字段与变量重排顺序
├── source_manifest.csv   # 源码与文档 SHA-256 清单
├── requirements.txt      # 锁定依赖（Windows x64 / CPython 3.11.13 / CPU-only）
├── DATA.md               # 数据取得、自采申请流程、CSV 样例与逐折窗口数
├── METHOD.md             # 公式对照、终稿差异与统计口径
└── CHECKS.md             # 本地 pip check、单元测试与短测记录
```

## 唯一受支持环境与实测记录

唯一支持环境：**Windows x64（`Windows-10-10.0.26100-SP0`）、CPython 3.11.13、PyTorch 2.6.0+cpu、NumPy 1.26.4、CPU-only（`--device cpu`，`threads=2`，不支持 CUDA）**。本地实测：

- `pip check`：`No broken requirements found.`
- `python -m unittest -v test_review`：`Ran 12 tests in 0.182s OK`

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe test_review.py
```

## 数据取得与自采申请

- **公开数据（A / B1 / B2，20 个 CSV）**：
  ```powershell
  git -c core.autocrlf=false clone https://github.com/panitsasi/JamShield-Dataset.git ..\JamShield-Dataset
  git -C ..\JamShield-Dataset -c core.autocrlf=false checkout --detach 6a44c02e5dafdefdfd628e1712335c95eb5c48b9
  ```
- **自采数据（C1 / C2，28 个 `round1` KPI CSV）**：无公开许可，按 [DATA.md](DATA.md) 向 `tangfengxiao@csu.edu.cn` 发送申请（附机构、用途、存储方式与 `manifest.csv`）。`run.py` 按协议所属数据集分别校验公开 20 个或自采 28 个 CSV 的行数与 SHA-256（`test_review.py` 校验 `manifest.csv` 全部 48 条记录）。

## 运行命令与一键脚本

`train`、`evaluate`、`verify` 必须使用相同的 `--out`（默认 `runs/`），并统一使用虚拟环境解释器 `.\.venv\Scripts\python.exe` 执行（将 `<协议>` 替换为 `A`、`B1`、`B2`、`C1`、`C2`，`<数据目录>` 替换为对应数据路径）：

```powershell
.\.venv\Scripts\python.exe run.py --list
.\.venv\Scripts\python.exe run.py prepare <协议> --raw <数据目录> --out runs
.\.venv\Scripts\python.exe run.py train <协议> --raw <数据目录> --out runs
.\.venv\Scripts\python.exe run.py evaluate <协议> --raw <数据目录> --out runs
.\.venv\Scripts\python.exe run.py verify <协议> --out runs
```

一键端到端执行（按顺序运行 `prepare` → `train` → `evaluate` → `verify`）：

```powershell
.\.venv\Scripts\python.exe run.py all <协议> --raw <数据目录> --out runs
```

## 核验标准与输出结构

`verify` 严格区分**实现完整性核验**与**论文数值比较**：产物哈希、切分、训练历史与逐样本预测一致即通过（返回退出码 `0`），同时在 `scores.csv` 中输出与论文参考值的精确差值（`signed_gap`、`abs_gap`、`sd_gap`），不以 `0.02` 容差作为等价复现通过条件。输出位于 `runs/fresh/<协议>/`：

```text
runs/fresh/<协议>/
├── scores.csv                 # mean、sample_sd、paper、paper_sd、signed_gap、abs_gap、sd_gap、exact_match、within_tolerance、sd_within_tolerance
├── folds.csv                  # 逐折指标、样本数与混淆矩阵
└── <种子>/<折>/               # run.json、split.json、history.csv、batches.csv、best.npz、predictions.npz、train_metrics.json、evaluate_metrics.json
```
