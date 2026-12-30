# 六轴教师向三轴学生迁移的实验与复核 · 2026-12-26

[四库主流蒸馏基线公平比较](fair_kd/README.md) · [选取依据](baseline_review.md) · [机制补充](fair_kd/mechanisms.md)

本轮以独立选型后的宏 F1 为主，默认强度和低剂量网格用于核查基线强度。下方两库实验属于此前的机制研究，单独解读。

先读[本地交叉重训结论](matched_cnn/README.md)，再查[研究框架与两项创新](../CONTRIBUTIONS.md)。去重力视图下，两库等权的教师优势为 6.407 个宏 F1 点，三轴 P2 学生换教师只提高 0.096 点。

**12 月 27 日复核**　[等剂量实验及动作分解](matched_cnn/center_review.md)修正了前轮对真实标签的归因。加入真实标签时，教师之间的监督差也减半。分开控制后，两库均观察到剂量效应，等剂量下更换共同目标的额外影响在 UCI HAR 更明确。[OAID 配对展示图](oaid/seed_example.png)同时标出单次案例和全种子均值。

[dot 的逐窗复核](../local_continuation_20261226/00_接续结论.md)与[预测数量互换](../local_continuation_20261226/math_ot_audit/00_数学诊断结果.md)使用前 192 份预测。后续补齐 48 份交叉对照，已完成其中建议的同录制段错位实验。复算与重训涉及同一批 41 名开发人员。

[OAID 辅助蒸馏独立复算](oaid/README.md)核对了 dot 的 480 个学生模型。投影的误差改善主要来自动作与人员均值，固定投影后换到本地 CNN 教师，增量方向的一致性很弱。该实验保留为机制检验，未计入冻结主表。

仓库提供代码、逐人结果和汇总表。逐窗缓存及云端原始 ZIP 留在本地。重新生成本地预测请按[运行约定](matched_cnn/protocol.md)和[复算命令](matched_cnn/README.md)执行。

## 原始交接与来源

[先读交接说明](delivery/00_先读_期刊研究路线与本地线程交接.md) · [三库五视图汇总表](delivery/reproduction/cross_library_synthesis/cross_library_summary.csv) · [综合图](delivery/figures/cross_library_common600.png) · [前轮幅值复核](../review_20261226/README.md)

**以下完整包由 dot 基于 516851f7 交付，收入 f89e77c2。** 早间检查点与完整包的实验文件相同，以完整包为准。阶段计划只记录当时进度。InclusiveHAR 仅有冻结方案和源模型，尚无外测结果。

**后续独立材料**　[云端对 f89e77c2 的审查和本地复算](cloud_f89e77c2/README.md)。云端新增了预测时也读取角速度的 CNN 对照。下方 dot 原交付目录保持原样。

**本地已完成**　[匹配教师与学生输入的交叉重训](matched_cnn/README.md)沿用 UCI HAR 和 MotionSense 开发人员，补齐教师强度、真实标签和同次录制内角速度错位对照。同步复核了 dot 的固定配额结果，并将其拆为净纠错和净保护。

## 报告与文献

- [HAR_三库五视图_期刊定位与最小补证](delivery/reports/HAR_三库五视图_期刊定位与最小补证.md)
- [HAR_数据缓存清单](delivery/reports/HAR_数据缓存清单.md)
- [HAR_期刊自主推进_阶段0](delivery/reports/HAR_期刊自主推进_阶段0.md)
- [HAR_期刊自主推进_阶段1](delivery/reports/HAR_期刊自主推进_阶段1.md)
- [HAR_期刊自主推进_阶段2](delivery/reports/HAR_期刊自主推进_阶段2.md)
- [HAR_期刊自主推进_阶段3](delivery/reports/HAR_期刊自主推进_阶段3.md)
- [HAR_期刊自主推进_阶段4](delivery/reports/HAR_期刊自主推进_阶段4.md)
- [HAR_动静幅值归一化_文献与冻结先导](delivery/literature/HAR_动静幅值归一化_文献与冻结先导.md)
- [HAR_类别级软标签_直接前史与创新边界](delivery/literature/HAR_类别级软标签_直接前史与创新边界.md)

## 实验与复现

[原始清单](delivery/manifest.json)记录了交付文件。保留 delivery 原有相对路径和子包，使用时分别解压到独立目录。[三库综合代码](delivery/reproduction/cross_library_synthesis/summarize.py)与[原 P2 决策包络附录](delivery/reproduction/envelope_reproduction/HAR_配额与宏F1包络复核附录.md)单列。

- [HAR_KU_class_teacher_stability_20261226](delivery/reproduction/HAR_KU_class_teacher_stability_20261226.zip)
- [HAR_KU_classdirection_CNN_full_results_20261226](delivery/reproduction/HAR_KU_classdirection_CNN_full_results_20261226.zip)
- [HAR_KU_幅值形状残差调制_完整四臂负结果](delivery/reproduction/HAR_KU_幅值形状残差调制_完整四臂负结果.zip)
- [HAR_KU_连续指数门控_完整先导与复现](delivery/reproduction/HAR_KU_连续指数门控_完整先导与复现.zip)
- [HAR_UCI_动静条件表示_分层对照_20261226](delivery/reproduction/HAR_UCI_动静条件表示_分层对照_20261226.zip)
- [HAR_UCI_原架构CNN_固定600步_全结果复现包](delivery/reproduction/HAR_UCI_原架构CNN_固定600步_全结果复现包.zip)
- [HAR_UCI_幅度交互_等容量对照_20261226](delivery/reproduction/HAR_UCI_幅度交互_等容量对照_20261226.zip)
- [HAR_UCI_第三库_先导复现](delivery/reproduction/HAR_UCI_第三库_先导复现.zip)
- [HAR_原P2_决策包络复算](delivery/reproduction/HAR_原P2_决策包络复算.zip)
- [KU_原CNN_冻结内外层完整实验与结果](delivery/reproduction/KU_原CNN_冻结内外层完整实验与结果.zip)
- [MOT完整核心机制闭环_冻结代码与全部派生结果](delivery/reproduction/MOT完整核心机制闭环_冻结代码与全部派生结果.zip)

## 外验准备

- [HAR_InclusiveHAR_28套LS_KDplus冻结源权重及联合外验合同](delivery/external_validation/HAR_InclusiveHAR_28套LS_KDplus冻结源权重及联合外验合同.zip)
- [HAR_外部独立验证库_冻结预案_20261226](delivery/external_validation/HAR_外部独立验证库_冻结预案_20261226.md)
