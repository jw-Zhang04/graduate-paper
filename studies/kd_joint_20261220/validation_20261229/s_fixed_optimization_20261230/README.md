# 25K 半强度蒸馏与机制复核（2026-12-30）

本目录为云端研究的精简本地接续入口。原始协议和统计表保留不改，主方法仍待定。

## 直接阅读

- [本轮实验结果](RESULTS_CN.md)、[冻结协议](PROTOCOL.md)、[复现说明](REPLAY.md)
- [三库对照总表](results_full/equal_library_contrasts.csv)、[分库绝对值](results_full/absolute_by_dataset.csv)、[分动作](results_full/action_F1_by_dataset.csv)、[纠错与误伤](results_full/four_cells_dataset.csv)、[逐人配对](results_full/paired_person_avg.csv)
- [预测中点对照](logit_midpoint/summary.json)、[四项机制导航](mechanism/README_机制目录导航.md)
- 已有的 [决策损失与分数次序复算](../decision_mechanism_extra_20261230/README.md) 不重复复制。

## 研究口径

25K 固定训练预算，AICOS、MotionSense、WISDM，70 名源验证受试者、25,933 窗，18 配对单元、72 模型；P3/M6/S6/Qhalf 四臂，两个新种子，1,200 步。等库 Macro-F1：P3 82.322%、Qhalf 81.833%、S6 81.770%、M6 81.625%。Qhalf−S6 +0.063 pp [−0.468,+0.626]；Qhalf−P3 −0.489 pp [−1.181,+0.153]；原始 NLL Qhalf−P3 −0.00674，区间跨零。半强度门槛未达到；不由此确定主方法。外层 h0 未参与。历史公平参照的 6.8K Prior6 与 25K Prior3 属于不同评价样本（主三库94人），不可混入本表。

## 存储边界

仅导入完整的轻量结果表、冻结协议、复算/绘图/训练代码、机制诊断和校验记录。72 个模型权重、18 组原始预测与逐呈现训练目标仍留于完整云端归档，节省本地空间；需要重放或进一步模型解释时，从归档选择性恢复 endpoints/，不必重新训练。源端轻量代码中的路径以原协议/REPLAY 为准，未在本地重跑。旧七小时包、历史实验及训练目录均未更动。

完整归档：HAR_20261230_三库半强度蒸馏与机制_统一交接.zip（319 MiB）（本地归档），SHA256 ed2b2bd69699f1e8be119d411bfc88d4061160425ed4392b886391035e4ee5a7。
