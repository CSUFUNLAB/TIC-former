# TIC-Former / C1 V21 与 C2 V22

本包是历史实验的训练源码及本次运行入口，不含原始采集、事件缓存、预训练权重或其他对比方法的第三方适配器。以本目录为工作目录，或用绝对路径调用脚本并将工作目录设为含 local_data 的原项目根目录。使用全新的 fit 输出目录。

## C1 V21

使用 10 × 36 事件输入。TIC-Former 输出残差，先验与残差的组合系数由每个种子的验证集从 0 到 1（步长 0.05）选择。训练程序直接打印的未校准结果不是最终结果。旧五点网格均值为 0.934343，本次细化网格均值为 0.952949。

种子 42、43、44 在验证集上选出的残差系数分别为 0.05、0.15、0.05，见 [C1 记录](../reports/C1.csv)。

若已有 local_data/v21/C1/all 下的 metadata.json、train.npz、val.npz、test.npz，直接训练。否则先在事件环境中执行 python tic_former_c1_c2_prepare.py C1，需 local_data/C1 的划分标签及下列四套事件缓存。

训练环境：Python 3.8.20、torch 2.4.1、numpy 1.24.4。CPU，种子 42、43、44。

    python c2_baselines.py --input events-c1 --tic-variant both --workers 3 --threads 1 --methods tic --seeds 42 43 44 --runs fit/c1_v21
    python score_v21.py fit

结果在 fit/c1_v21，包含 folds.csv、scores.csv、SHA256SUMS.txt。score_v21.py 调用原 tic_former_c1_c2_calibrate.py 的 C1 分支。

## C2 V22 Combined

依赖授权的 local_data/c2_v11、c2_v15、c2_v16、c2_v17 四套事件缓存，来自 28 条记录的 KPI 及数据包统计，不能只从 28 个 KPI CSV 直接还原。使用 Python 3.10，先安装 requirements-events.txt。建议 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS 均设为 1。

    python -m pip install -r requirements-events.txt
    python fit_v22.py fit/c2_v22

fit_v22.py 依次训练投影、矩、分布特征、共识与事件分支，再调用 score_v22.py。三个独立组合分别使用 42/43/44、1044/1045/1046、2046/2047/2048。每个组合的四折均值为一次成绩。结果见 fit/c2_v22/results，哈希见 fit/c2_v22/SHA256SUMS.txt。若仅计分且 results 尚未生成，可单独运行 python score_v22.py fit/c2_v22。

原 tic_former_c2_gate.py 使用冻结的 V17 分支及基准表；V22 不是单个神经主干。每折先融合组内三个种子的预测，再等权平均四个负载折的分数。[三组结果](../reports/C2_groups.csv)分别为 0.841683、0.818210、0.802742，均值 ± 样本标准差为 0.820878 ± 0.019607。首页列出第一组的四折均值，详见[逐折记录](../reports/C2.csv)。

## 来源与核验

原始训练模块未改写。fit_v22.py、score_v21.py、score_v22.py 为批量运行及新结果计分入口。check_events.py 与 verify_historical.py 只用于既有核验包，不参与训练。历史试验曾分析同批留出数据，不能视为独立新测试。非本包目标的协议、基线及历史报告命令可能需要额外文件。

historical/model/Tattn.py 参考 Anomaly Transformer，许可见 licenses/。本包仅供有权使用相关代码和数据的人员使用。
