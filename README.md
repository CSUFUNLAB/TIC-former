# TIC-Former

[TIC-Former: Load-Robust Cross-Layer Learning for Wireless Interference Identification Under Traffic-Domain Shift](https://doi.org/10.1109/JSTSP.2026.3753099) · IEEE Journal of Selected Topics in Signal Processing

## 实验记录

下表按协议选取团队已有实验中的较高记录。各行使用不同的训练、特征和计分版本，不是同一固定模型的五协议独立复现。论文原值不参与计分。

| 实验协议 | 论文原值 | 团队最佳记录 | 绝对差距 |
|:--|--:|--:|--:|
| [A](reports/A.csv) | 0.977 | **0.973781** | 0.003219 |
| [B1](reports/B1.csv) | 0.938 | **0.931794** | 0.006206 |
| [B2](reports/B2.csv) | 0.954 | **0.904273** | 0.049727 |
| [C1](reports/C1.csv) | 0.921 | **0.952949** | 0.031949 |
| [C2](reports/C2.csv) | 0.858 | **0.841683** | 0.016317 |

- **A（表 V）**：服务器训练，干扰正类 F1。A 目录保留运行时快照，其他协议不使用这个目录的入口。
- **B1、B2（表 VI）**：历史紧凑训练，分别为跨场景正类 F1、跨干扰族二类 Macro-F1。7 折、3 折，先在种子内等权平均。沿用历史窗口化和良性划分，不与新版时间切分混用。未启用域对抗与跨域对比损失。
- **C1（表 II）**：V21，七类 E2E Macro-F1。输入为 10 × 36 事件特征。每个种子在验证集上从 0 到 1 以 0.05 步长选择先验加残差的系数，分别为 0.05、0.15、0.05。旧 0.25 步长结果为 0.934343。
- **C2（表 IV）**：V22 Combined，七类 E2E Macro-F1。表中为第一组：每折先融合种子 42、43、44 的预测，再平均四个负载折，不是三次独立组合的平均值。

A、B1、B2、C1 均为种子 42、43、44 的均值。[C2 三次组合](reports/C2_groups.csv) 分别是 0.841683、0.818210、0.802742，均值 ± 样本标准差为 **0.820878 ± 0.019607**。后两组使用 1044–1046 和 2046–2048。已有留出结果曾用于版本比较，不能当作新的盲测。

## 核对表格

在仓库根目录运行，无需原始数据或深度学习依赖：

```bash
python verify_reports.py
```

该命令从 48 行分折混淆矩阵重算主指标，核对折、种子及组合完整性。它不执行训练，也不验证原始数据或权重。

## 从数据运行

以下各节均从仓库根目录开始，分别使用独立环境和全新输出目录。公开数据为 [JamShield 固定快照](https://github.com/panitsasi/JamShield-Dataset/tree/6a44c02e5dafdefdfd628e1712335c95eb5c48b9/data)，将 RAW 换为只包含 20 个原始 CSV 的绝对路径，保留原始字节。自采数据、缓存、权重及逐样本预测不在仓库内。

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

先阅读[事件数据要求及依赖](events/README.md)。除 28 个自采 KPI 文件外还需要授权事件缓存，不能仅靠 KPI 文件从头生成。可通过论文通讯作者申请，说明用途、所需版本及保管方式，取得授权后再使用。C1 使用历史 CPU 训练环境，C2 使用独立 Python 3.10 环境。

```bash
cd events
python c2_baselines.py --input events-c1 --tic-variant both --workers 3 --threads 1 --methods tic --seeds 42 43 44 --runs fit/c1_v21
python score_v21.py fit
```

```bash
cd events
python -m pip install -r requirements-events.txt
python fit_v22.py fit/c2_v22
```

C1 查看 fit/c1_v21/scores.csv。C2 查看 fit/c2_v22/results/by_group.csv 的第 1 组及 scores.csv 的全组均值。第三方许可见 [B/THIRD_PARTY.md](B/THIRD_PARTY.md) 与 [events/licenses](events/licenses)。

