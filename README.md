# TIC-Former | 从原始 KPI 到独立核验

论文：TIC-Former: Load-Robust Cross-Layer Learning for Wireless Interference Identification under Traffic-Domain Shift. [DOI](https://doi.org/10.1109/JSTSP.2026.3753099)。

本目录提供五个协议的 **TIC-Former 新实现**、本地历史实验的计数与证据索引。新实现依据终稿公式重建，不是生成论文表格的原始提交。未取得原文逐折最终配置和完整搜索日志。新实现未完成全量三种子训练，不能引用下方旧成绩作为新代码的成绩。对比方法只提供历史计数复算，本包不支持从头训练整张表的全部基线。

## 安装与运行

唯一验证环境：Windows x64、CPython 3.11.13、PyTorch 2.6.0+cpu、NumPy 1.26.4。仅用 CPU；不要求旧环境。下列为 PowerShell 命令，先将路径改为已有的两个原始数据目录。建议在新目录操作。

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -V
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py build.py --check
& $py test_review.py
$J = "D:\data\JamShield-Dataset\data"
$C = "D:\data\approved-round1"
& $py run.py train A  --raw $J
& $py run.py train B1 --raw $J
& $py run.py train B2 --raw $J
& $py run.py train C1 --raw $C
& $py run.py train C2 --raw $C
```

- `prepare`：例如 `python run.py prepare C2 --raw <KPI目录>`。校验清单，导出原始行边界、特征和归一化参数。正式训练自动重做此步，不依赖预生成缓存。
- `train`：按协议跑全部折及 42/43/44 三个种子，从随机初始化开始，选定最佳验证轮次后才生成测试预测。缺原始数据报错，不回退到归档。每个输出目录只写一次，重复试验请加 `--out runs2`。
- `evaluate`：用同一数据和输出目录加载新权重重推，逐样本对照保存的概率、类型和判决。没有新权重会失败。
- `verify`：无需训练或原始 CSV，从新生成的逐样本预测独立计算混淆矩阵和分数，核对配置、验证集选轮、检查点、划分和预测哈希。正式运行退出码 0 表示该协议列出的指标均通过，2 表示至少一项超过容差，缺文件、配置不一致等异常返回非零。训练成功不等于数值达标。
- `recount`：例如 `python run.py recount C2`。仅读取旧计数，输出至 `runs/recount/C2/scores.csv`，不验证训练。无数据时只能用此模式查看历史值。
- `--smoke`：仅用于 train、evaluate、verify；每类每负载每分区最多 2 个样本、1 轮，独立输出到 `runs/smoke`，通过只表示流程可用。正式核验不接受短测记录。

### 逐协议核验

```powershell
& $py run.py evaluate A  --raw $J
& $py run.py verify A
& $py run.py evaluate B1 --raw $J
& $py run.py verify B1
& $py run.py evaluate B2 --raw $J
& $py run.py verify B2
& $py run.py evaluate C1 --raw $C
& $py run.py verify C1
& $py run.py evaluate C2 --raw $C
& $py run.py verify C2
```

表 II 验证 C1 的 Alarm F1、FAR、Type MF1、E2E MF1；表 IV 验证 C2 的 Alarm F1、Type MF1、四个留出负载及其平均 E2E MF1。表 V 验证 A 的准确率、精确率、召回率、正类 F1、FAR、FNR。表 VI 分别验证 B1、B2 的 F1、FAR、FNR。各均值按绝对差不超过 0.02 判定，不对标准差设目标。只检验 TIC-Former 行，并非整表确认。

`runs/fresh/<协议>/scores.csv` 记录指标、类集、阈值、每种子均值、样本标准差及差值。`folds.csv` 包含每种子每折的混淆矩阵（行是真值、列是预测）。每个种子/折子目录保存 `run.json`、`split.json`、`history.csv`、`best.npz`、`predictions.npz` 与指标。无 pickle 权重。源代码、清单与数据哈希用于版本核对，不构成第三方签名。

## 已有本地实验（不是以上新代码的训练成绩）

|协议|方法与证据|论文主指标|本地值|绝对差|
|---|---|---:|---:|---:|
|A|紧凑版，3 份预测|0.977|0.966269|0.010731|
|B1|紧凑版，21 份预测|0.938|0.931794|0.006206|
|B2|紧凑版，9 份预测|0.954|0.904273|0.049727|
|C1|含事件先验，3 份预测|0.921|0.934343|0.013343|
|C2|Direct，12 份混淆矩阵|0.858|0.707468|0.150532|
|C2|V22 Combined，4 折分支组合|0.858|0.841683|0.016317|

最后一行只作参照，不能代表单模型或三个独立种子的结果。A 的历史窗口随机划分可能共享原始观测，新版先按时间切分。C1 旧先验按验证集选择权重，C2 Direct 曾使用事件特征，均非当前 37 维重建路径。旧 A/B1/B2 学习率 0.002、上限 12 轮；旧 C1/C2 Direct 学习率 0.002、上限 18 轮。历史记录中的软件版本不是安装要求。

[配置、公式和协议](METHOD.md) · [数据取得与版本](DATA.md) · [核验清单](source_manifest.csv) · [本地训练证据](archive/local_evidence.csv) · [48 组旧验证曲线与选择记录](archive/selection_history.json) · [旧分数复算](archive/scores.csv)。

保管原始运行目录的作者可执行 `python audit_local.py <local_runs目录>` 核对 297 组公开数据实验、3 组 C1、12 组 C2 Direct 和 4 折组合，输出路径仅含相对路径。该命令不加载模型，仅检查可用权重摘要和预测/计数；不替代新模型验证。旧权重与逐样本数据不在发布包内。
