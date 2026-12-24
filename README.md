# TIC-Former

[TIC-Former: Load-Robust Cross-Layer Learning for Wireless Interference Identification under Traffic-Domain Shift](https://doi.org/10.1109/JSTSP.2026.3753099)  
IEEE Journal of Selected Topics in Signal Processing

本仓库提供 TIC-Former 的数据处理、模型训练、评估与指标复算源码。输入为按时间排列的跨层 KPI，模型融合时间和变量两路表示，先判断是否存在干扰，再对自采数据中的干扰类型进行识别。

## 论文与实验对应关系

| 论文表号 | 协议 | 实验任务 | 主指标 |
|---|---|---|---|
| 表 II | C1 | 全域训练 | 七类 E2E Macro-F1 |
| 表 IV | C2 | 跨负载泛化 | 七类 E2E Macro-F1 |
| 表 V | A | 闭集干扰识别 | 干扰正类 F1 |
| 表 VI | B1 | 跨链路场景泛化 | 干扰正类 F1 |
| 表 VI | B2 | 跨干扰族泛化 | 二类 Macro-F1 |

[实验索引](experiments.csv)列出各协议的四步命令及输出路径。范围为上述表格的 TIC-Former 行，不包括其他基线、历史集成成绩或预训练权重。各协议使用三个随机种子独立训练，先对同一种子的各折等权平均，再计算种子间均值和样本标准差。

## 一条命令运行

先按下方说明安装依赖并准备数据。在已安装依赖的 Python 环境中，从仓库根目录执行所需协议：

| 协议 | 训练、权重评估和复算 |
|---|---|
| A | `python train.py A --raw data/jamshield` |
| B1 | `python train.py B1 --raw data/jamshield` |
| B2 | `python train.py B2 --raw data/jamshield` |
| C1 | `python train.py C1 --raw data/round1` |
| C2 | `python train.py C2 --raw data/round1` |

[train.py](train.py) 依次执行 prepare、train、evaluate 和 verify。模型定义在 [run.py 的 TIC_Former](run.py#L352)，[fit](run.py#L862) 使用 AdamW 进行反向传播和参数更新。[experiment](run.py#L978) 逐折、逐种子构建模型，并保存或加载检查点。

仅检查全流程时，在上述命令末尾加 `--smoke`。短测先检查完整原始数据，再抽取小样本训练一轮，不执行 C1/C2 的候选配置搜索，结果保存在 `runs/smoke/<协议>/`，不代表正式训练成绩。正式运行不加 `--smoke`。切换输出目录使用 `--out <新目录>`。

## 环境

Windows x64，CPython 3.11.13，PyTorch 2.6.0+cpu，NumPy 1.26.4。以下命令在仓库根目录的 PowerShell 中运行：

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python run.py --list
& $python -m unittest -q test_review
& $python train.py --help
```

## 数据

按[数据说明](DATA.md)取得 CSV 并直接放在下列目录，不要再嵌套一层文件夹。原始数据不随源码分发。运行单个协议只需要对应的数据集。

- `data/jamshield/`：A、B1、B2 使用 JamShield 的 20 个 CSV。
- `data/round1/`：C1、C2 使用经授权的 28 个自采 merged KPI CSV。

[文件清单](manifest.csv)提供文件名、行数和 SHA-256；[字段清单](features.csv)列出两个数据集的输入顺序。各折先划分记录再生成窗口，标准化参数只从训练集估计。

## 分步运行

以协议 A 为例，在上面的 PowerShell 会话中执行：

```powershell
& $python run.py prepare A --raw data/jamshield --out runs
& $python run.py train A --raw data/jamshield --out runs
& $python run.py evaluate A --raw data/jamshield --out runs
& $python run.py verify A --out runs
```

其他协议按 [experiments.csv](experiments.csv) 切换协议名及数据目录。重复训练同一协议时，请为整套命令指定新的 `--out` 目录，避免覆盖已有记录。

| 命令 | 功能 | 主要输出 |
|---|---|---|
| `prepare` | 校验数据并检查每折划分 | `runs/prepared/<协议>/<折>/split.json` |
| `train` | 训练并保存验证集选出的权重及测试预测 | `runs/fresh/<协议>/<种子>/<折>/` |
| `evaluate` | 重新加载权重，核对划分和预测 | 同目录下的 `evaluate_metrics.json` |
| `verify` | 检查配置、文件和预测，独立复算各折指标 | `runs/fresh/<协议>/folds.csv`、`scores.csv` |

`verify` 成功表示产物通过一致性检查，不代表训练成绩与论文相同。报告保留实测均值、样本标准差及与论文的差值，不以分差作为退出条件。

## 方法与配置

[方法说明](METHOD.md)对应论文公式、损失和训练策略。[基础配置](configs.json)与 `run.py` 中的配置一致；C1、C2 还在每折源验证集上选择候选配置。[论文配置](paper_config.json)记录论文搜索范围。原实验逐折选参日志及公开数据原始切分未恢复，本版具体选择见方法和数据说明。
