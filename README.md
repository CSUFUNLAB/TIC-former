# TIC-Former

[TIC-Former: Load-Robust Cross-Layer Learning for Wireless Interference Identification under Traffic-Domain Shift](https://doi.org/10.1109/JSTSP.2026.3753099)

IEEE Journal of Selected Topics in Signal Processing

## 实验结果

| 实验 | 指标 | 论文参考值 | 本地实测值 | 绝对差值 |
|---|---|---:|---:|---:|
| tic-former A | F1 | 0.977 | 0.966269 | 0.010731 |
| tic-former B1 | F1 | 0.938 | 0.931794 | 0.006206 |
| tic-former B2 | Macro-F1 | 0.954 | 0.904273 | 0.049727 |
| tic-former C1 | E2E Macro-F1 | 0.921 | 0.934343 | 0.013343 |
| tic-former C2 | E2E Macro-F1 | 0.858 | 0.841683 | 0.016317 |

A、B1、B2 为紧凑配置从头训练的结果。C1 使用历史 V21 的校准输出，C2 使用历史 V22 Combined 的多路报警和类型投票结果，不是单个神经网络的得分。论文数值仅用于对照。

查看 [A、B1、B2 重训对照表](reports/comparison.csv) 和 [各折记录](reports/folds.csv)。B2 主模型与论文差值超过 0.02。对照表和归档计数不参与训练、选择检查点或推理。

## 运行

### A、B1、B2 从头训练

新环境建议使用 Python 3.10 或 3.11，依赖见 `requirements.txt`。本次 CPU 重训使用 Python 3.8.20、PyTorch 2.4.1 和 NumPy 1.24.4；预处理及离线传统分类器使用 Python 3.10、NumPy 1.26.4、pandas 2.3.3、scikit-learn 1.5.1。新环境不锁定旧版 PyTorch，不保证跨版本逐位一致。只加载自己训练的权重或其他可信文件。

进入仓库根目录。将 RAW 替换为包含 JamShield 原始 CSV 的目录，20 个文件须与 `experiments/public/manifest.csv` 中的名称和 SHA-256 一致。使用全新的数据输出目录。默认只训练 TIC-Former，不读取历史权重、预测或论文分数。

```bash
python -m pip install -r requirements.txt
python run.py --list
python experiments/public/prepare.py --raw RAW --out local_data
python run.py comparison/A
python run.py comparison/B1
python run.py comparison/B2
```

随机种子为 42、43、44。AdamW 初始学习率 0.002，批量 256，最多 12 轮；验证指标连续 4 轮不提升即停止。载入验证集最优权重后预测测试集，分类阈值固定为 0.5。每个种子先对各折等权平均，再报告三个种子的均值和样本标准差。A、B1、B2 分别包含 1、7、3 折。

若要训练全部对比方法，先将 UPSTREAM 替换为授权的 APTF、SoftShape 和 TimeMixer 源码所在的父目录。所需文件的相对路径和版本校验值见 `experiments/public/prepare_adapters.py`。已有适配文件也可通过 `--adapters WORK` 指向含 `local_adapters/` 的目录。

```bash
python experiments/public/prepare_adapters.py UPSTREAM
python run.py comparison/A --method all
python run.py comparison/B1 --method all
python run.py comparison/B2 --method all
```

每次训练写入独立的 `results/<协议>/<时间戳>/`。各折保存配置、验证选择、权重、预测和混淆矩阵；全部任务完成后生成 `scores.csv`。使用 `--workers 1` 可降低并行内存需求。

可指定一个不存在的输出目录。以下示例先训练 B1，再核对标签、预测、最优轮次、混淆矩阵和均值：

```bash
python run.py comparison/B1 --out results/b1_test
python experiments/public/verify.py B1 results/b1_test
```

A 按窗口随机划分，有重叠窗口，不能据此判断独立采集场景下的泛化能力。JamShield 对照是离线适配，不是在线切换系统。B1 留出场景，B2 留出干扰类型。各评测使用相应的固定划分，论文参考值不作为选模依据。

### 历史复算

以下命令仅从归档的混淆矩阵复算指标，使用 Python 3.8 及以上版本，无需下载权重。

```bash
python run.py comparison/A --recount
python run.py comparison/B1 --recount
python run.py comparison/B2 --recount
python run.py comparison/C1
python run.py comparison/C2
```

复算不启动训练。C1 和 C2 的默认入口报告归档实验。模型代码见 [TIC_Former.py](experiments/common/model/TIC_Former.py)。

使用已准备好的授权数据时，另可训练不加事件先验的 C1 对照及 C2 上下文网络。下面的 WORK 是工作目录；这些命令不是上表 C1、C2 历史分数的从头复现。

```bash
python experiments/C1/train.py --workspace WORK --method tic --out results/c1_direct
python experiments/C2/train.py --data WORK/local_data --out results/c2_context
python experiments/C2/evaluate.py --data WORK/local_data --out results/c2_context
```

C1 读取 `WORK/local_data/v21/C1/all` 的训练、验证和测试分区；C2 上下文网络读取 `WORK/local_data/C2` 和 `WORK/local_data/v21_time/C2`。缺少这些数据时只能复算归档计数。

## 数据与核验

A、B1 计算正类 F1，B2 计算两类的宏平均 F1。C1 在每个种子内合并各负载窗口后计算七类宏平均 F1，再对三个种子取均值。C2 在各留出负载上单独计分，再对四折取均值。V22 Combined 在每折先合并分支预测再计分。C1、C2 使用既有采集记录，不是独立新采集测试。

本仓库不分发原始数据、训练权重及本地生成的第三方适配文件。相关代码来源见 [第三方声明](THIRD_PARTY.md)。拥有相应数据和记录的用户可将以下命令中的 WORK 替换为授权工作目录。

```bash
python -m pip install -r requirements.txt
python run.py comparison/C1 --workspace WORK
python run.py comparison/C2 --workspace WORK
```

A、B1、B2 使用 `--recount --workspace WORK`。该选项从本地预测记录或权重重新计算混淆矩阵，与仓库记录逐折比对。C1 需要 WORK 下的 `local_data/v21/C1`、`local_runs/c1_v21_scaled_suite` 和 `local_adapters`；C2 需要 `local_runs/c2_direct` 和 `local_runs/c2_v22_combined`。A、B1、B2 使用 `local_runs/public_suite` 和 `local_runs/public_plain`。

