# TIC-Former 方法说明

## 公式与代码

|终稿公式|模型中的位置|操作|
|---|---|---|
|9|MCDA.forward|沿时间计算均值与总体标准差，开方前加 epsilon|
|10|MCDA.moment|拼接均值、标准差，MLP 得到上下文|
|11|MCDA.scale|按查询拼接上下文与嵌入，线性层后 Softplus 加 epsilon|
|12|MCDA.forward / kernel|按时间距离和查询尺度计算高斯核|
|13|MCDA.forward / p|行和加 epsilon 归一化|
|14|QKV.forward|各头点积除以头维数平方根|
|15|MCDA.forward / a|在 softmax 前加入 beta log(P+epsilon)|
|16|MCDA.forward / time|加权汇聚 V，合并多头|
|17|TIC_Former.forward / t|时间流按时间均值池化|
|18|TIC_Former.var、DualBlock.variable|按层排序变量，投影十步序列，生成变量 Q、K、V|
|19|DualBlock.forward / weights|变量分数先加掩码再 softmax|
|20|direction_mask|行 i 是查询，列 j 是键；j>i 为负无穷，其余为 0|
|21|DualBlock.mlp|变量注意力乘 V 后合并各头、MLP|
|22|TIC_Former.forward / v|变量流按变量均值池化|
|23|TIC_Former.gate|双流拼接后线性投影、sigmoid|
|24|TIC_Former.forward / z|g*t+(1-g)*v|
|25|MCDA.forward / kl|先验与未加先验的内容注意力双向 KL，时间求和，按样本、头、层平均|
|26|TIC_Former.objective、GRL|梯度反转后的表示拼接任务标签 one-hot，对源域计算交叉熵；判别器正常更新|
|27|TIC_Former.objective、supervised_contrast|任务交叉熵、跨域同类监督对比、条件域损失、关联正则；不把同域同类当负样本，无正样本的锚点跳过|

实现选择：共享编码器、双流残差与 LayerNorm。alarm 输出 2 类；type_head 输出 6 类，只在真实干扰上训练。两个任务分别计算监督目标和域项，关联正则只加一次。不向推理传递类别、负载或目标域统计量。公开数据仅使用二分类头。A 不加域损失；B1/B2 用源场景或源干扰族代替负载作域监督。无归属的良性样本标为 -1，仅作任务样本与对比负样本。域损失只在有标签的源干扰上计算，不启用类型头。

## 训练与选参

- [基础配置](configs.json)：宽度 128，4 头，2 层，前馈维度 256，批量 64。AdamW，学习率 0.0002，权重衰减 0.001，dropout 0.10，最多 60 轮。源验证集 Macro-F1 连续 10 轮未提升即早停，平分保留较早轮。
- A 不启用域监督。B1/B2 使用代理域，GRL 系数在前 10 轮线性增至 0.1。基础配置的域损失、监督对比和关联损失权重依次为 1、0.05、0.2。
- C1/C2 的每折先用种子 41 比较 base 和 gradual。后者将学习率改为 0.0001，dropout 改为 0.15，GRL 上限改为 0.05、预热期改为 15 轮，对比权重改为 0.10。只传入训练和验证数据，取验证分数较高者，平分选 base。选择记录在 `selection/<折>/selection.json`。
- 正式训练使用 42、43、44。各折重置 Python、NumPy、PyTorch 和 DataLoader 随机状态。软件与配置见 `run.json`，逐轮记录见 `history.csv`。本版采用 CPU 环境，不保证不同硬件上逐位一致。
- [论文给出的搜索范围](paper_config.json)与本版实际执行配置分开记录。公开数据的时间边界和代理域是本版选择，详细定义见 [DATA.md](DATA.md)。



DomainBalancedSampler 每轮取 ceil(训练样本数/批量) 个满批，小样本批量不超过训练集大小。按域轮转，域内按类轮转，队列耗尽后重洗再取。因此少数组可重复，部分多数组样本当轮可能未抽到；均衡只用于训练，验证和测试不重采样。B 的良性配额为训练集良性比例乘批量后取整。batches.csv 中 dN 是原始域编号，B 按 FOLDS、C 按 LOADS 从零编号，unlabeled 表示无域标注。run.json 记录文件哈希，verify 核验每轮批数、顺序、批量、域覆盖与均衡性。

## 统计口径

Stage-1 干扰概率 >= 0.5 才输出类型，否则输出 clean。类别 F1 = 2TP/(2TP+FP+FN)，无分母记 0。A/B1 报干扰正类 F1，B2 报 clean、interference 两类 F1 算术均值，FAR=FP/(TN+FP)，FNR=FN/(TP+FN)。C1/C2 主指标为 clean 加 type1 至 type6 七类 F1 等权均值。Type MF1 仅按真实干扰样本计算，不排除漏报。C1 在每个种子中合并全负载的预测。B1、B2、C2 先各折计分，在每个种子内等权平均；最后计算三个种子均值和样本标准差 sqrt(sum((x_i-mean)^2)/2)。A 论文只报告均值。
