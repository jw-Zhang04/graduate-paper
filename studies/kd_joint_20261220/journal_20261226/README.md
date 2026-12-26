# 期刊研究交接 · 2026-12-26

[先读交接说明](delivery/00_先读_期刊研究路线与本地线程交接.md) · [三库五视图汇总表](delivery/reproduction/cross_library_synthesis/cross_library_summary.csv) · [综合图](delivery/figures/cross_library_common600.png) · [前轮幅值复核](../review_20261226/README.md)

**这是外部线程基于 516851f7 交付的开发实验。** 早间检查点的实验文件与完整包相同，以下以完整包为准。阶段报告中的计划和进度按撰写时间理解。本次本地只核对文件与目录完整性，未执行包内代码、重训模型或核实外验库使用史。InclusiveHAR 仅有冻结方案和源模型，尚无外测结果。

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
