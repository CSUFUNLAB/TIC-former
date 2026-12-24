# TIC-Former

[TIC-Former](https://doi.org/10.1109/JSTSP.2026.3753099)（IEEE JSTSP）用于背景流量负载变化下的跨层无线干扰识别。本仓库为论文表 II、IV、V、VI 中 TIC-Former 五个协议（`A`、`B1`、`B2`、`C1`、`C2`）的近似重实现与独立核验流程（不含全表基线重训；原论文逐折选参日志及公开基准原始划分未找回，`A`/`B1`/`B2` 属非等价重实现）。

## 目录结构

```text
GitHub/
├── run.py                # 统一入口：prepare / train / evaluate / verify / recount
├── test_review.py        # 单元测试（公式、采样器、划分与指标）
├── configs.json          # 五协议固定执行配置快照
├── paper_config.json     # 论文第 V-B 节搜索范围
├── manifest.csv          # 48 个原始 CSV 的行数、字节数与 SHA-256
├── features.csv          # 两套 37 维 KPI 字段与变量重排顺序
├── source_manifest.csv   # 源码与文档 SHA-256 清单
├── requirements.txt      # Python 3.11.13 CPU 锁定依赖
├── DATA.md               # 数据取得方式、申请流程、样例与逐折窗口数
├── METHOD.md             # 公式对照、终稿差异与统计口径
├── CHECKS.md             # 本地 pip check、单元测试与短测记录
└── archive/              # 历史旧计数归档（不作本版成绩）
```

## 环境与安装

唯一受支持环境为 **Windows x64、CPython 3.11.13、PyTorch 2.6.0+cpu、NumPy 1.26.4**。在 `GitHub/` 目录安装 [requirements.txt](requirements.txt)：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe test_review.py
```

## 数据准备

- **公开数据（A / B1 / B2）**：拉取 [JamShield-Dataset](https://github.com/panitsasi/JamShield-Dataset/tree/6a44c02e5dafdefdfd628e1712335c95eb5c48b9/data) 固定提交 `6a44c02e5dafdefdfd628e1712335c95eb5c48b9` 的 `data/`（20 个 CSV）。
  ```powershell
  git -c core.autocrlf=false clone https://github.com/panitsasi/JamShield-Dataset.git ..\JamShield-Dataset
  git -C ..\JamShield-Dataset -c core.autocrlf=false checkout --detach 6a44c02e5dafdefdfd628e1712335c95eb5c48b9
  ```
- **自采数据（C1 / C2）**：按 [DATA.md](DATA.md) 流程向 `tangfengxiao@csu.edu.cn` 申请 28 个 `round1` KPI CSV。

## 快速开始

先列出受支持的协议与折名，再按 `prepare` → `train` → `evaluate` → `verify` 顺序执行（四步须使用相同的 `--out`）：

```powershell
python run.py --list
python run.py prepare A --raw ..\JamShield-Dataset\data
python run.py train A --raw ..\JamShield-Dataset\data
python run.py evaluate A --raw ..\JamShield-Dataset\data
python run.py verify A
```

## 常用命令与选项

|命令 / 选项|用途|
|---|---|
|`python run.py --list`|查看受支持的动作、协议、折名、种子与输出结构|
|`prepare` / `train` / `evaluate` `<协议> --raw <目录>`|数据校验与切分 / 三种子训练 / 回载权重逐样本核验|
|`verify <协议>`|从保存的预测独立重算指标与精确差值（超 `0.02` 容差返回退出码 `2`）|
|`recount C2`|仅复算 `archive/` 历史计数，不训练|
|`--out <目录>`|指定输出根目录，默认使用 `runs/`（正式产物位于 `runs/fresh/`）|
|`--device cpu\|cuda`|指定运行设备，默认 `cpu`|
|`--smoke`|单轮小样本流程检查，不作论文成绩证据|

- 五协议参考与配置：见 [METHOD.md](METHOD.md)（公式对照、`DomainBalancedSampler`、`B1`/`B2` 代理域说明）与 [configs.json](configs.json)（固定配置 `128/4/2/256`、种子 `42/43/44`、Stage-1 阈值 `0.5`）。

## 输出结构

```text
runs/fresh/<协议>/
├── scores.csv                 # 三种子均值、sample_sd、paper_sd、signed_gap、abs_gap、sd_gap、exact_match、within_tolerance
├── folds.csv                  # 逐折指标与混淆矩阵
└── <种子>/<折>/
    ├── run.json               # 配置、环境、各产物 SHA-256 哈希
    ├── split.json             # 逐文件边界、窗口计数与 test_id_hash
    ├── history.csv            # 逐轮训练损失与源验证 Macro-F1
    ├── batches.csv            # 逐批域采样配比
    ├── best.npz               # 验证最优模型权重
    ├── predictions.npz        # 逐样本真实标签与预测输出
    ├── train_metrics.json     # 训练期测试指标与混淆矩阵
    └── evaluate_metrics.json  # 独立回载权重复核指标与混淆矩阵
```
