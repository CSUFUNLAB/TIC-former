# static-v3 实测检查（非正式成绩）

Windows x64 / CPython 3.11.13 / torch 2.6.0+cpu / numpy 1.26.4（唯一受支持环境；硬件：CPU-only，`cuda=None`、`cudnn=None`）。锁定依赖与完整 `pip freeze` 见 [requirements.txt](requirements.txt)。以下记录来自本次本地执行。

## 环境与单元测试

```text
python -m pip check
No broken requirements found.
python -m unittest -v test_review
test_balanced_batches (test_review.ReviewTests.test_balanced_batches) ... ok
test_binary_transfer (test_review.ReviewTests.test_binary_transfer) ... ok
test_fixed_mcda (test_review.ReviewTests.test_fixed_mcda) ... ok
test_gate_and_heads (test_review.ReviewTests.test_gate_and_heads) ... ok
test_gradients_and_repeatability (test_review.ReviewTests.test_gradients_and_repeatability) ... ok
test_grl (test_review.ReviewTests.test_grl) ... ok
test_mcda_bias (test_review.ReviewTests.test_mcda_bias) ... ok
test_metrics (test_review.ReviewTests.test_metrics) ... ok
test_order_and_direction (test_review.ReviewTests.test_order_and_direction) ... ok
test_paper_config (test_review.ReviewTests.test_paper_config) ... ok
test_positive_pairs (test_review.ReviewTests.test_positive_pairs) ... ok
test_split_and_scaler (test_review.ReviewTests.test_split_and_scaler) ... ok

----------------------------------------------------------------------
Ran 12 tests in 0.131s

OK
```

固定 MCDA 例：输入为 2×2 单位阵，Q=K=0，V=I，单头、beta=1，尺度为 ln(2)+1e-6。输出第一行约为 [0.7389810002, 0.2610189998]，双向 KL 总和为 0.4974070246。test_fixed_mcda 以双精度断言。这是公式自检，不是原作者检查点输出。

## 实际短测训练日志

使用 manifest.csv 对应的 20+28 份文件。各协议依次执行 train、evaluate、verify，加 --smoke；train 与 evaluate 使用 --raw。每个分区每个类别和域最多两例，单轮。下表为 history.csv 中第 1 轮的 train_loss，保留六位。三个种子均完成权重回载及逐样本复核。短测不做 0.02 验收。

|协议|折|42|43|44|
|---|---|---:|---:|---:|
|A|all|36.159042|36.875744|38.627239|
|B1|10db|46.727596|41.217018|38.162910|
|B1|20db|43.880577|40.414135|38.322914|
|B1|25db|42.889202|40.497364|39.143990|
|B1|additional_end_devices|47.084587|40.907787|39.423737|
|B1|dynamic_gain|42.814297|40.493473|39.265835|
|B1|los|46.533707|40.074623|38.464928|
|B1|nlos|46.512756|41.289036|38.241196|
|B2|constant|37.665714|34.443947|38.943916|
|B2|random|35.520771|35.312042|39.888020|
|B2|reactive|34.605362|34.007805|41.059196|
|C1|all|45.484955|37.532707|44.598969|
|C2|bg10M|44.618397|37.023335|44.097969|
|C2|bg20M|44.731220|37.092896|43.790195|
|C2|bg2M|45.428154|37.310799|44.745636|
|C2|bg35M|44.435429|36.971657|43.827019|

## 仅采样核验

完整训练划分，种子 42，仅迭代一轮采样器，不更新权重。15 折共 3729 批；每批每一源域覆盖所有有域标注的类别。A 不涉及分域。

```csv
protocol,fold,source_domains,training_windows,batches,min_per_domain,max_per_domain,max_gap
B1,10db,6,12626,198,7,8,1
B1,20db,6,11902,186,7,8,1
B1,25db,6,12625,198,7,8,1
B1,additional_end_devices,6,12714,199,7,8,1
B1,dynamic_gain,6,9895,155,7,7,0
B1,los,6,12094,189,7,8,1
B1,nlos,6,10947,172,7,8,1
B2,constant,2,10208,160,21,22,1
B2,random,2,9828,154,21,21,0
B2,reactive,2,9783,153,21,21,0
C1,all,4,26421,413,16,16,0
C2,bg2M,3,24826,388,21,22,1
C2,bg10M,3,24824,388,21,22,1
C2,bg20M,3,24831,388,21,22,1
C2,bg35M,3,24831,388,21,22,1
```

## 正式非 smoke 实测摘要（协议 A，三种子）

在 `Windows-10-10.0.26100-SP0` / `CPython 3.11.13` / `torch 2.6.0+cpu` / `numpy 1.26.4` 下依次执行 `prepare A`、`train A`、`evaluate A`、`verify A`（全部退出码 `0`）：

- `positive_F1`：`0.971751 ± 0.002286`（`seed42=0.969176`、`seed43=0.973542`、`seed44=0.972535`，`signed_gap=-0.005249`）
- `accuracy`：`0.962214 ± 0.003339`（`signed_gap=-0.006786`）；`precision`：`0.979424 ± 0.009931`；`recall`：`0.964276 ± 0.005447`
- `FAR`：`0.042042 ± 0.020836`；`FNR`：`0.035724 ± 0.005447`
