# TIC-Former

论文：[TIC-Former: Load-Robust Cross-Layer Learning for Wireless Interference Identification under Traffic-Domain Shift](https://doi.org/10.1109/JSTSP.2026.3753099)，IEEE Journal of Selected Topics in Signal Processing。

## 源码版本与范围

本次提交供静态核对，范围为表 II、IV、V、VI 中 TIC-Former 的五个协议。目标是近似实现主方法并提供可检查的实验流程，不含整表基线重训与排名复核。平台的实际运行成绩由复现人员独立提交。下表为论文参考值，不是本版训练成绩。

|表|协议|评估任务|折数|主指标|论文值|
|---|---|---|---:|---|---:|
|II|C1|全负载，场次内时间切分|1|七类 E2E Macro-F1|0.921|
|IV|C2|留一负载|4|七类 E2E Macro-F1|0.858|
|V|A|闭集二分类|1|干扰正类 F1|0.977|
|VI|B1|留一链路场景|7|干扰正类 F1|0.938|
|VI|B2|留一干扰族|3|clean 与 interference 的 Macro-F1|0.954|

本版 static-v3 基于 [static-v2](https://github.com/CSUFUNLAB/TIC-former/tree/1a78705a8cf14b3e903c0ab588422dd775cfe11d) 修订。run.py SHA-256：5980be38a46a0fec7c6de11fb056d670aa34e3c8702db8fff67760f9085ac18c。见 [源码清单](source_manifest.csv)、[公式和差异](METHOD.md)、[短测记录](CHECKS.md)。

## 论文训练配置

论文采用 AdamW，以源域验证集 Macro-F1 早停，GRL 可预热。模型宽度 128–160，注意力头数 4 或 8，层数 2 或 3，前馈维度 256–640，dropout 0.10–0.15，学习率 0.0001–0.0002，权重衰减 0.001，训练预算 60–100 轮。背景域、监督对比、关联损失权重分别为 1.0、0.05–0.10、0.2–1.0，GRL 系数上限 0.05–0.10。各协议使用三个独立训练种子。

[论文配置](paper_config.json) 对应终稿 Experimental Setup and Metrics，记录搜索范围，不是逐折最优值。原始提交哈希、逐折最终参数及完整搜索日志尚未定位。

## 本版执行配置

训练参数取自 run.py 的 BASE_CFG、CONFIG；[configs.json](configs.json) 是对应快照，不是命令行覆盖文件。五协议均使用宽度 128、4 头、2 层、FFN 256、dropout 0.10、批量 64、AdamW、学习率 0.0002、权重衰减 0.001、最多 60 轮。验证 Macro-F1 连续 10 轮未严格提高则提前停止，平分保留较早轮。固定种子 42、43、44，Stage-1 阈值 0.5。

|协议|标签和任务|实际优化项|
|---|---|---|
|A|闭集二分类|告警交叉熵、关联损失|
|B1、B2|二分类，分别使用训练集链路场景、干扰族作代理域|告警交叉熵、跨域监督对比、条件域判别、关联损失|
|C1、C2|二类告警、真实干扰上的六类类型判别|两任务交叉熵、跨负载监督对比、条件域判别、关联损失|

B1/B2 的代理域是本版实现选择，不是业务负载标签。仅源训练干扰有域编号；同为干扰且域不同的样本构成正对，良性样本参与告警和对比负样本，不参与域分类。此时条件域头只观察干扰类，不能视为两类均有域标注。C1/C2 使用源负载，按任务类别构造跨负载正对。对比权重 0.05、温度 0.07，域损失权重 1、GRL 0.1，关联项只加一次。

多域采样：B1/B2 在有域标注的干扰样本上均分源域配额，按训练集比例另外抽取良性样本；C1/C2 先均分源负载，再轮转任务类别。批内各源域数量差不超过 1。A 仅随机打乱。逐批组成写入 batches.csv 并由 verify 核对。

## 数据与切分

[manifest.csv](manifest.csv) 列出 48 个 CSV 的文件名、行数、字节数、SHA-256；[features.csv](features.csv) 列出两套 37 维字段和变量顺序。[DATA.md](DATA.md) 列出逐文件映射、16 个划分的训练/验证/测试清单、窗口数和边界检查。

- A/B1/B2：使用 [JamShield 固定版本](https://github.com/panitsasi/JamShield-Dataset/tree/6a44c02e5dafdefdfd628e1712335c95eb5c48b9/data) 的 20 个 CSV。文件内按 station 分组、sample 排序。窗口长 10，步长 5。A 和 B1/B2 的良性组按原始记录约 56%/14%/30% 分割。B1/B2 的留出干扰只在测试集，其余干扰按 80%/20% 划分训练与验证。公开协议没有找回原始划分和代理域定义，因此 A/B1/B2 属于非等价重实现，不声称与原实验划分相同。
- C1/C2：向论文通讯作者 tangfengxiao@csu.edu.cn 申请 round1 的 28 份 merged KPI CSV，注明单位、用途、存储与访问范围，附清单，获书面许可后使用。C1 约 64%/16%/20%；C2 留出一档负载，源域按 80%/20% 切分。窗口长 10，步长 1。
- 先划分记录再生成窗口，只从训练窗口估计归一化参数。同一场次不同时间段可属于不同分区，不把时间切分描述为独立采集。

## 运行命令

本项目**唯一受支持环境**为 **Windows x64、CPython 3.11.13、PyTorch 2.6.0+cpu、NumPy 1.26.4**，依赖完全锁定于 [requirements.txt](requirements.txt)（已替代早期文档中 Python 3.8 / PyTorch 2.4.1 / NumPy 1.24.4 的说明）。在 `GitHub` 目录使用 PowerShell；准备好对应数据后运行。单协议（以 `A` 为例，其他协议 `B1`/`B2`/`C1`/`C2` 同理，若指定 `--out` 则四步须保持一致）可直接运行：

```powershell
python run.py prepare A --raw <路径>
python run.py train A --raw <路径>
python run.py evaluate A --raw <路径>
python run.py verify A
```

完整环境安装、测试与五协议批量命令如下（若只运行公开数据，将 `$protocols` 设为 `"A","B1","B2"`）：

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py test_review.py
& $py run.py --list
git -c core.autocrlf=false clone https://github.com/panitsasi/JamShield-Dataset.git ..\JamShield-Dataset
git -C ..\JamShield-Dataset -c core.autocrlf=false checkout --detach 6a44c02e5dafdefdfd628e1712335c95eb5c48b9
$J = "..\JamShield-Dataset\data"
$C = "D:\data\approved-round1"
$protocols = "A","B1","B2","C1","C2"
foreach ($p in $protocols) {
    $raw = if ($p -in "C1","C2") { $C } else { $J }
    & $py run.py prepare $p --raw $raw
    if ($LASTEXITCODE -ne 0) { throw "prepare $p" }
    & $py run.py train $p --raw $raw
    if ($LASTEXITCODE -ne 0) { throw "train $p" }
    & $py run.py evaluate $p --raw $raw
    if ($LASTEXITCODE -ne 0) { throw "evaluate $p" }
    & $py run.py verify $p
    if ($LASTEXITCODE -ne 0) { Write-Warning "$p verify exit $LASTEXITCODE" }
}
```

prepare 检查数据，输出边界与标准化统计。train 从随机初始化训练，不加载归档。evaluate 重新读取原始数据与最佳检查点，核对逐样本输出。verify 独立从保存的预测重算指标。每轮实验须使用新的输出目录；更换目录时，四步均附加相同的 `--out` 路径。命令正常完成返回 0；正式 verify 返回 2 表示至少一项均值超差，参数错误也可能返回 2，须结合控制台区分。缺文件、哈希不符或日志不一致返回非零。train 返回 0 不等于成绩达标。

## 核验规则与产物

先在各折独立计分，每种子等权平均各折，再对三种子求算术均值和样本标准差（分母 2）。C1 合并同一种子的全负载测试样本。C2 的 Type MF1 按所有真实干扰计分，包括漏报；E2E 按最终七类判决计分。`scores.csv` 同时记录 `mean`、`sample_sd`、`paper`、`paper_sd`、`signed_gap`、`abs_gap`、`sd_gap`、`exact_match` 与 `within_tolerance`；验收容差仅作阈值检查，不单独作为精确吻合依据，不用旧分数替代本次运行。

- 表 II：Alarm F1、FAR、Type MF1、E2E MF1。表 IV：Alarm F1、Type MF1、各留出负载及平均 E2E MF1。
- 表 V：Accuracy、Precision、Recall、F1、FAR、FNR。表 VI：分协议核对 F1、FAR、FNR。
- 正式运行后，`runs/fresh/<协议>/<种子>/<折>/` 生成 run.json、split.json、history.csv、batches.csv、best.npz、predictions.npz、train_metrics.json；evaluate 另写 evaluate_metrics.json。协议目录的 folds.csv 保存逐折指标和混淆矩阵，scores.csv 保存三种子均值、标准差、参考值和差值。上述为**输出约定**，本次静态提交不包含当前版本的完整三种子训练产物。
- `--smoke` 只检查流程。可选 `python run.py recount C2` 仅复算 archive 目录的旧计数，不训练。旧 B2 为 0.904273，较论文低 0.049727；旧 C2 Direct 为 0.707468，低 0.150532。V22 Combined 是组合输出，不计作单模型的三种子成绩。旧计数不用于选参或排名。
