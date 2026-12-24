# 模型与训练核验

根目录 run.py 是可执行的完整源码。build.py 将 prepare.py、experiments/common/model/TIC_Former.py、verify.py、train.py 合成为同一入口，省去本地模块导入。修改模块后运行 python build.py，再运行 python build.py --check。只读单个文件时可直接审阅 run.py。source_manifest.csv 标注推荐送审文件，不控制外部平台。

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
|27|TIC_Former.objective、supervised_contrast|任务交叉熵、跨负载同类监督对比、条件域损失、关联正则；不把同域同类当负样本，无正样本的锚点跳过|

实现选择：共享编码器、双流残差与 LayerNorm。alarm 输出 2 类；type_head 输出 6 类，只在真实干扰上训练。两个任务分别计算监督目标和域项，关联正则只加一次。不向推理传递类别、负载或目标域统计量。公开基准无真实负载标签或类型任务，故只有 alarm 和关联正则，不伪造域标签。

## 训练与选择

[逐协议固定配置](configs.json) 由 train.CONFIG 导出。新实现选用宽度 128、4 头、2 层、FFN 256、dropout 0.10；AdamW，学习率 0.0002，权重衰减 0.001，最多 60 轮，源验证 Macro-F1 连续 10 轮未严格提高即停，平分取较早轮。批量 64，beta=1，温度 0.07，背景/对比/关联权重为 1/0.05/0.2，GRL 固定 0.10。训练顺序由种子控制，不依据测试结果选模型。

论文给出宽度 128–160、4/8 头、2/3 层、FFN 256–640、dropout 0.10–0.15、学习率 0.0001–0.0002、权重衰减 0.001、60–100 轮以及背景/对比/关联/最大 GRL 1/0.05–0.10/0.2–1/0.05–0.10。上述新配置在范围内，未定位原论文的逐折超参数搜索日志、最终选参表及对应原始检查点；不能推断为原选参结果。archive/selection_history.json 只对应已留存的本地复现实验。

每折重置 Python random、NumPy、PyTorch CPU/CUDA、DataLoader generator 和 worker。开启确定性算法，禁用 cuDNN benchmark；CUDA 分支未实测，发布环境仅 CPU。没有跨硬件逐位一致的保证。

## 统计口径

Stage-1 干扰概率 >= 0.5 才输出类型，否则输出 clean。类别 F1 = 2TP/(2TP+FP+FN)，无分母记 0。A/B1 报干扰正类 F1，B2 报 clean、interference 两类 F1 算术均值，FAR=FP/(TN+FP)，FNR=FN/(TP+FN)。C1/C2 主指标为 clean 加 type1 至 type6 七类 F1 等权均值。Type MF1 仅按真实干扰样本计算，不排除漏报。C1 在每个种子中合并全负载的预测。B1、B2、C2 先各折计分，在每个种子内等权平均；最后计算三个种子均值和样本标准差 sqrt(sum((x_i-mean)^2)/2)。A 论文只报告均值。
