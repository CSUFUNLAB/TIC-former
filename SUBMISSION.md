# 论文管理平台填写参考

## 复现步骤

Windows x64，CPython 3.11.13、PyTorch 2.6.0+cpu、NumPy 1.26.4。执行 python -m pip install -r requirements.txt、python -m pip check、python build.py --check 和 python test_review.py。按 DATA.md 获取 JamShield 的 20 个 CSV 或申请 28 个自采 round1 KPI 文件，版本以 manifest.csv 的 SHA-256 为准。P 分别替换为 A、B1、B2、C1、C2，RAW 替换为对应的 CSV 文件夹。依次执行 python run.py train P --raw RAW、python run.py evaluate P --raw RAW、python run.py verify P。固定种子 42、43、44，五协议均从头训练。历史计数复算命令为 python run.py recount P，不等于重新训练。各折划分、环境、选轮、权重及预测保存在 runs/fresh 下。

## 论文预期结果

论文主指标：表 II C1 七类 E2E Macro-F1 0.921；表 IV C2 四折平均 E2E Macro-F1 0.858；表 V A 干扰正类 F1 0.977；表 VI B1 干扰正类 F1 0.938、B2 二类 Macro-F1 0.954。按种子先等权平均各折，再求三种子均值与样本标准差。以 verify.py 所列各项均值绝对偏差不超过 0.02 为本次验收目标，非保证成绩。当前新实现通过短流程测试，全量成绩待验证。历史紧凑版 B2 为 0.904273，C2 Direct 为 0.707468，均超差，C2 组合结果不能替代主干成绩。

## 源码选择

若系统支持勾选源码，请参考 source_manifest.csv 的 source 列并核对实际读取内容。若只能选一个文件，选根目录 run.py，其中直接包含数据处理、模型、训练与核验，而不是单纯分发器。若能选多个，另勾选 prepare.py、experiments/common/model/TIC_Former.py、train.py、verify.py、manifest.csv、configs.json、features.csv、requirements.txt、METHOD.md、DATA.md 和测试。平台上的标记与检查状态以提交端为准，仓库内 CSV 本身不能修改平台。

## 核验范围

已在独立 CPU 环境完成依赖检查、7 项单元测试，核对 48 份本地原始 CSV 并生成 16 个划分；共 48 个种子/划分短测完成训练、保存、重载、推理和指标复算。另以临时副本检查了拒绝短测冒充全量、预测被改动及文件缺失。当前不具备原论文逐折最终选参日志、全部对比方法的新训练证据或可随包分发的自采数据授权。不得将本次短测、旧预测复算或参数范围内的新配置写成原文全量复现。
