# 云端定向干预与决策复核接续（2026-12-30）

来源：用户指定原 ZIP `C:\Users\ASUS\Downloads\HAR_Intervention_1f00449d.zip`，固定版本 1f00449d249871ac436400f0b7d538d8f7fd22f2。原包 65,981,488 字节，SHA-256 50ee374b151d27acb4c17217932b5278b89b89742981a60242affeb76c08b6e8，418 成员 CRC 全通过。原包保留不动；以下只保存 80 个新派生小型成员，另加清单与导航；1 个字节级重复代码提供现有路径，337 个大证据文件由原 ZIP 恢复。模型权重、逐窗推断、详细配对行与完整探针数组不复制到此目录。

## 数据和协议（原云端报告，作为待独立审查的来源）

- [原完整报告](HAR_Intervention_1f00449d.md)、[原协议](investigation/protocol.md)、[数学与工程方法](investigation/METHODS.md)。协议在训练已开始、正式汇总前记录，不是前瞻注册；保留 M 目标超界更正、作废的 AICOS 四个终点记录。
- 新双传感器源端按共同时间轴与原训练清单重建；四库 83 人 31,024 窗，主三库 70 人 28,326 窗、KU 另列。与既有三库 25,933 分类窗、94 人历史性能表不混合；不以 WISDM 原行号跨清单配对。
- 原报告 144 个有效 CNN 终点、48 个冻结头、三个岭回归平滑档；450 步两种子；P3/P6、M3/M6、Plus/Minus。这里的 P/M 是新实现，不是旧 S3/S6 或独立选参协议，镜像两臂配平只保证相互控制，不保证与原教师逐行熵一致。所有样本和结果的使用边界按原协议。
- [训练日志](investigation/results/training_log.txt)、[训练目标核验](investigation/results/loss_check.csv)、[设计汇总](investigation/results/designs.csv)；12 个折的矩阵、先验、固定索引和审计 CSV/NPZ 保留在 investigation/results/runs。保留 [重复输入核查](investigation/results/input_repeats.csv)、[去重敏感性](investigation/results/dedup_sensitivity.csv)；报告未做去重重训。这里不将检查结果包装成独立外验或效果结论。

## 关键派生结果与复现

- [逐人/逐种子成绩](investigation/results/person_level.csv)、[逐人配对差](investigation/results/person_difference.csv)、[主要水平](investigation/results/levels.csv)、[差值表](investigation/results/differences.csv)、[折/种子](investigation/results/fold_seed.csv)。
- [全部读出](investigation/results/all_readouts.csv)、[冻结头区间](investigation/results/frozen_main_ci.csv)、[冻结头逐人](investigation/results/frozen_person.csv)、[冻结头优化](investigation/results/frozen_optimization.csv)、[岭探针汇总](investigation/results/probe_summary.csv)与[探针逐人](investigation/results/probe_rows.csv)；[预测类别查表](investigation/results/readout_decomp.csv)、[影子反例](investigation/results/shadow_mean.csv)、[排序/偏置证书](investigation/results/certificates.csv)。须区别读出、状态响应与真实分类表现。
- [决策流汇总](investigation/results/flow_summary.csv)、[联合人员重抽](investigation/results/flow_intervals.csv)、[逐人流量](investigation/results/flow_people.csv)、[动作流量](investigation/results/flow_actions.csv.gz)、[具体对手去向](investigation/results/destination_events.csv)、[角速度分层置换](investigation/results/gyro_permutation.csv)；配对详细索引在原档 investigation/results/pair_index.csv.gz。
- 其余派生小表全部列于[完整 SHA-256 清单](MANIFEST_SHA256.csv)。清单包括每个原成员精确路径、拆包字节数、SHA、保留状态、重复项所在本地相对路径、未选原因。另有[仅省略项索引](OMITTED_MEMBERS.csv)。复跑须先按清单恢复所需成员，代码复制至独立空目录再执行；不能直接运行这里的已归档代码并覆盖输出。
- investigation/mirror.py 原成员与前轮 [镜像代码](../cloud_review_1f00449d/review/mirror.py) 完全同 SHA，仅记录索引、复现副本可从前轮复制或原包提取；其他代码保留原目录结构。参见[前轮云端复审](../cloud_review_1f00449d/README.md)和[三轮客观综合](../REPORT_20261230_三轮研究客观综合.md)。

导入只作选择性、字节不变的证据整理：未执行所提供的代码、未训练、未据报告确定研究结论；主方法依然待定。

## 本地独立复核（同日追加，不替代云端原文）

- [原教师锚与决策难度分层](independent_anchor_audit/README.md)：重算144终点，发现H响应主要来自P6已正确且非主要对手窗口；原锚F1、H、AUC、NLL与区间完整保留。
- [数据来源、人员及144权重前向重放](independent_provenance_audit/README.md)：新WISDM时间戳、重复试次、训练协议边界；不宣称重放了全训练历史。
- [镜像控制与实际训练权重](independent_design_audit/README.md)：12格、24随机流配平、P6锚反例及动作AUC。
- [冻结头、非第一名重排及原预测三值负控](independent_head_audit/receipt.json)：独立代码及汇总，记录logits排序与概率变化的区别，未保留或重建头参数。
- [近距竞争流、WISDM真实时间戳与偏置证书](independent_flow_audit/README.md)：303048端点、联合区间、源身份和跨种子反例。
- [独立复算文件SHA256](INDEPENDENT_SHA256.csv)。上述只读核验和新诊断没有重新训练学生、未选择新主方法。
