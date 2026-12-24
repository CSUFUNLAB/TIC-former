# 数据取得与预处理

- 公开数据：[JamShield-Dataset](https://github.com/panitsasi/JamShield-Dataset/tree/6a44c02e5dafdefdfd628e1712335c95eb5c48b9/data)。使用提交 6a44c02e5dafdefdfd628e1712335c95eb5c48b9，取包含 4 个 benign 和 16 个 jammer CSV 的 data 目录，按 manifest.csv 的原始字节 SHA-256 核对。遵守数据提供方授权；此包不代授许可、不镜像原文件。若哈希不符先检查版本和 Git 的换行转换，不要直接改清单。
- 自采数据：需取得作者授权。可按论文通讯地址 tangfengxiao@csu.edu.cn 联系，主题建议用“Request: TIC-Former round1 merged KPI CSVs, DOI 10.1109/JSTSP.2026.3753099”，提供姓名、单位、用途和保存方式，附 manifest.csv 并说明需要 28 个 round1 文件。是否提供、是否能转发及使用条件以权利人书面答复为准，当前没有公开许可。没有授权文件不能独立运行 C1/C2 的训练和权重评估。原始范围从 merged KPI CSV 开始，不包含从原始网络抓包生成 KPI 的上游采集系统。
- 历史权重与逐样本输出不在发布包中。新训练不需要预训练权重。哈希确认文件身份，不能取代数据、权重或获取授权。
- 自采 round1 CSV 格式样例（表头需包含 `timestamp,label,bg_bw,round` 及 24 个基础 KPI 字段，数值为示例）：
  ```csv
  timestamp,label,bg_bw,round,rel_time,target_rssi_mean,target_rssi_std,target_iat_mean,target_iat_std,global_rssi_mean,global_rssi_std,target_rate_mean,target_rate_std,global_is_malformed_mean,global_is_malformed_std,target_retry_bit_mean,target_retry_bit_std,target_nav_duration_mean,target_nav_duration_std,target_pkt_count,global_nav_duration_mean,global_nav_duration_std,global_pkt_count,app_throughput_mbps,app_jitter_ms,app_lost_packets,app_total_packets,app_loss_percent
  1700000000.2,clean,10M,1,0.2,-42.5,1.2,0.004,0.001,-44.1,2.0,54.0,0.0,0.0,0.0,0.02,0.14,120.0,15.0,50,150.0,22.0,80,9.8,1.1,0,200,0.0
  ```

## 划分和特征

[字段顺序](features.csv) 标注零基索引、变量流重排位置。run.py 中 prepare.py 段的 tracks、features、split_ranges、prepare 是实际执行代码。清单列出文件名、行数、字节数和 SHA-256；不拼接采集场次，按字段名取值，不用文件名中的功率标签作为特征。非有限数与空值补零。

A/B1/B2：每个文件按 station 分组、sample 排序，验证 attack，取 37 个原始计数及物理测量字段，不输入 station、sample、attack。窗口长度 10，步长 5。A 与公开数据中的 clean 轨迹在每组取前 70% 为开发集，开发集前 80% 训练、余下验证，末 30% 测试。B1 对 10db、20db、25db、additional_end_devices、dynamic_gain、los、nlos 逐一留出干扰场景；B2 对 constant、random、reactive 逐一留出干扰族。留出干扰全部测试，其余干扰 80/20 时间切分训练/验证。B1/B2 的 split.json 用 proxy_train_counts 列出各源场景或源干扰族的训练窗口数。留出组、良性组及验证和测试样本不分配训练域。该公开基准时间切分是本次防窗口重叠的重建选择，不声称为原论文唯一划分。

C1/C2：7 类 × 4 个背景负载，每文件核对 label、bg_bw、round，时间排序，去掉开头 10 条预热记录。共 41,989 条原始 KPI，切分前 41,457 个可用窗口。24 维基础特征中含相对时间；增加 5 个标准差/(均值绝对值+1e-6)、5 个两倍标准差及 NAV/速率、重试/速率、丢包/总包三个比值，分母加 1e-6。方向约束前将时间上下文放首位，其后 PHY、MAC、APP。窗口长度 10，步长 1。

C1 每文件按时间取前 80%，再取其中前 80% 为训练，其余验证，原末 20% 测试；切分后分别为 26,421 / 6,431 / 8,101 个窗口。C2 依次留出 bg2M、bg10M、bg20M、bg35M（LR-05/25/50/87），源文件 80/20 时间切分。测试标签不参与调参。所有协议先切分后窗口化，边界向下取整；仅用训练窗口按样本和时间维计算各字段均值及总体标准差，标准差小于 1e-8 时取 1。split.json 的区间是左闭右开，offset 为预热偏移。

## 逐折文件与窗口数

下表按本版 split_ranges 和已生成的划分记录核对。J 表示公开数据，K 表示自采数据，编号定义见下表。区间包括首尾，计数顺序为训练/验证/测试。同一编号出现在不同列时使用同一采集组的不相交行区间，并非重复使用整份文件。

|协议 / 折|训练文件|验证文件|测试文件|窗口数|
|---|---|---|---|---:|
|A / all|J01-J20|J01-J20|J01-J20|10222/2483/5443|
|B1 / 10db|J02-J20|J02-J20|J01, J07-J10|12626/3078/2551|
|B1 / 20db|J01, J03-J04, J07-J20|J01, J03-J04, J07-J20|J02, J05-J10|11902/2901/3456|
|B1 / 25db|J01-J02, J04-J20|J01-J02, J04-J20|J03, J07-J10|12625/3075/2556|
|B1 / additional_end_devices|J01-J16, J18-J20|J01-J16, J18-J20|J07-J10, J17|12714/3105/2442|
|B1 / dynamic_gain|J01-J03, J05-J10, J12, J16-J20|J01-J03, J05-J10, J12, J16-J20|J04, J07-J11, J13-J15|9895/2408/5972|
|B1 / los|J01-J17, J19-J20|J01-J17, J19-J20|J07-J10, J18|12094/2943/3219|
|B1 / nlos|J01-J11, J13-J15, J17-J18|J01-J11, J13-J15, J17-J18|J07-J10, J12, J16, J19-J20|10947/2679/4655|
|B2 / constant|J07-J20|J07-J20|J01-J10|10208/2487/5578|
|B2 / random|J01-J10, J16-J20|J01-J10, J16-J20|J07-J15|9828/2394/6055|
|B2 / reactive|J01-J15|J01-J15|J07-J10, J16-J20|9783/2396/6114|
|C1 / all|K01-K28|K01-K28|K01-K28|26421/6431/8101|
|C2 / bg2M|K01-K02, K04-K06, K08-K10, K12-K14, K16-K18, K20-K22, K24-K26, K28|K01-K02, K04-K06, K08-K10, K12-K14, K16-K18, K20-K22, K24-K26, K28|K03, K07, K11, K15, K19, K23, K27|24826/6075/10367|
|C2 / bg10M|K02-K04, K06-K08, K10-K12, K14-K16, K18-K20, K22-K24, K26-K28|K02-K04, K06-K08, K10-K12, K14-K16, K18-K20, K22-K24, K26-K28|K01, K05, K09, K13, K17, K21, K25|24824/6074/10370|
|C2 / bg20M|K01, K03-K05, K07-K09, K11-K13, K15-K17, K19-K21, K23-K25, K27-K28|K01, K03-K05, K07-K09, K11-K13, K15-K17, K19-K21, K23-K25, K27-K28|K02, K06, K10, K14, K18, K22, K26|24831/6076/10361|
|C2 / bg35M|K01-K03, K05-K07, K09-K11, K13-K15, K17-K19, K21-K23, K25-K27|K01-K03, K05-K07, K09-K11, K13-K15, K17-K19, K21-K23, K25-K27|K04, K08, K12, K16, K20, K24, K28|24831/6078/10359|

### 边界核对

对每个文件及站点组，按排序后的相对行号定义 [0,a)、[a,b)、[b,n)。某区间 [u,v) 的起点为 u+k×stride，仅保留起点+10≤v 的窗口；该区间数量为 max(0,1+floor((v-u-10)/stride))。留出组 a=b=0，非留出干扰源组 b=n。逐组核对了三个区间相接且无交叉，按公式累计的窗口数与上表一致。只在训练窗口拟合均值及标准差。该检查排除同一组相同行跨分区，不等于跨场次独立性，也不检验采集前的重复记录。

### 文件映射

B1 匹配不含扩展名的文件名末尾完整场景标记；B2 匹配干扰族前缀。良性文件使用时间划分，不归入任何干扰留出组。K 文件的类别与负载还须与 label、bg_bw 两列一致。

|编号|CSV|干扰族或类别|场景或负载|原始行数|
|---|---|---|---|---:|
|K01|exp_clean_pwr10dBm_bg10M_round1_merged_kpi.csv|clean|bg10M|1497|
|K02|exp_clean_pwr10dBm_bg20M_round1_merged_kpi.csv|clean|bg20M|1497|
|K03|exp_clean_pwr10dBm_bg2M_round1_merged_kpi.csv|clean|bg2M|1500|
|K04|exp_clean_pwr10dBm_bg35M_round1_merged_kpi.csv|clean|bg35M|1499|
|K05|exp_type1_pwr10dBm_bg10M_round1_merged_kpi.csv|type1|bg10M|1499|
|K06|exp_type1_pwr10dBm_bg20M_round1_merged_kpi.csv|type1|bg20M|1498|
|K07|exp_type1_pwr10dBm_bg2M_round1_merged_kpi.csv|type1|bg2M|1497|
|K08|exp_type1_pwr10dBm_bg35M_round1_merged_kpi.csv|type1|bg35M|1498|
|K09|exp_type2_pwr10dBm_bg10M_round1_merged_kpi.csv|type2|bg10M|1502|
|K10|exp_type2_pwr10dBm_bg20M_round1_merged_kpi.csv|type2|bg20M|1499|
|K11|exp_type2_pwr10dBm_bg2M_round1_merged_kpi.csv|type2|bg2M|1498|
|K12|exp_type2_pwr10dBm_bg35M_round1_merged_kpi.csv|type2|bg35M|1499|
|K13|exp_type3_pwr10dBm_bg10M_round1_merged_kpi.csv|type3|bg10M|1502|
|K14|exp_type3_pwr10dBm_bg20M_round1_merged_kpi.csv|type3|bg20M|1498|
|K15|exp_type3_pwr10dBm_bg2M_round1_merged_kpi.csv|type3|bg2M|1502|
|K16|exp_type3_pwr10dBm_bg35M_round1_merged_kpi.csv|type3|bg35M|1498|
|K17|exp_type4_pwr10dBm_bg10M_round1_merged_kpi.csv|type4|bg10M|1501|
|K18|exp_type4_pwr10dBm_bg20M_round1_merged_kpi.csv|type4|bg20M|1502|
|K19|exp_type4_pwr10dBm_bg2M_round1_merged_kpi.csv|type4|bg2M|1500|
|K20|exp_type4_pwr10dBm_bg35M_round1_merged_kpi.csv|type4|bg35M|1500|
|K21|exp_type5_pwr10dBm_bg10M_round1_merged_kpi.csv|type5|bg10M|1499|
|K22|exp_type5_pwr10dBm_bg20M_round1_merged_kpi.csv|type5|bg20M|1498|
|K23|exp_type5_pwr10dBm_bg2M_round1_merged_kpi.csv|type5|bg2M|1501|
|K24|exp_type5_pwr10dBm_bg35M_round1_merged_kpi.csv|type5|bg35M|1499|
|K25|exp_type6_pwr10dBm_bg10M_round1_merged_kpi.csv|type6|bg10M|1503|
|K26|exp_type6_pwr10dBm_bg20M_round1_merged_kpi.csv|type6|bg20M|1502|
|K27|exp_type6_pwr10dBm_bg2M_round1_merged_kpi.csv|type6|bg2M|1502|
|K28|exp_type6_pwr10dBm_bg35M_round1_merged_kpi.csv|type6|bg35M|1499|
|J01|constant_jammer_gaussian_10db.csv|constant|10db|3920|
|J02|constant_jammer_gaussian_20db.csv|constant|20db|3927|
|J03|constant_jammer_gaussian_25db.csv|constant|25db|3918|
|J04|constant_jammer_gaussian_dynamic_gain.csv|constant|dynamic_gain|2857|
|J05|constant_jammer_pulse_20db.csv|constant|20db|1452|
|J06|constant_jammer_triangle_20db.csv|constant|20db|3096|
|J07|data_benign_1.csv|benign|benign|15531|
|J08|data_benign_2.csv|benign|benign|3009|
|J09|data_benign_3.csv|benign|benign|3472|
|J10|data_benign_4.csv|benign|benign|7884|
|J11|random_jammer_cos_dynamic_gain.csv|random|dynamic_gain|3512|
|J12|random_jammer_gaussian_NLOS.csv|random|nlos|3290|
|J13|random_jammer_pulse_dynamic_gain.csv|random|dynamic_gain|4272|
|J14|random_jammer_saw_tooth_dynamic_gain.csv|random|dynamic_gain|7084|
|J15|random_jammer_triangle_dynamic_gain.csv|random|dynamic_gain|3400|
|J16|reactive_jammer_cos_NLOS.csv|reactive|nlos|3195|
|J17|reactive_jammer_gaussian_additional_end_devices.csv|reactive|additional_end_devices|3375|
|J18|reactive_jammer_gaussian_LOS.csv|reactive|los|7232|
|J19|reactive_jammer_square_NLOS.csv|reactive|nlos|4725|
|J20|reactive_jammer_triangle_NLOS.csv|reactive|nlos|3335|
