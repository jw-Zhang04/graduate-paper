# 前期实验索引

当前轻量惯性 HAR 研究见[两项贡献与历次实验回顾](../studies/kd_joint_20261220/CONTRIBUTIONS.md)和[实验索引](../studies/kd_joint_20261220/README.md)。

## 已发布的前期实验

本科 #112 原视频方案在[同一套素材分组](video_kd_pilot/grouped_v2/protocol.md)上比较两种教师。[预训练教师实验](video_kd_pilot/pretrained_teacher/README.md)提供 RLVS 开发折纠错及学生传递结果。[原教师的独立选轮实验](video_kd_pilot/epoch_threshold_review/README.md)和[固定 15 轮的三库结果](video_kd_pilot/grouped_v2/thesis_results.csv)提供对应基线及跨来源参照。

[RLVS 与 Hockey Fight 的视频蒸馏实验](video_kd_pilot/README.md)比较同一轻量视频学生的硬标签、标签平滑与蒸馏训练，检查训练后期的过拟合及跨场景表现。

[MotionSense 固定标注时长与蒸馏收益](motionsense_fixed_duration/README.md)在两人和四人提供相同总时长录制时，比较轻量学生的标签平滑与经典蒸馏。

[2026-11-27 多方向先导实验](exploration_20261127/README.md)涵盖训练人员覆盖、跨数据集混合、概率校准、教师软目标、时间感受野和传感器位置。

[单腕部署的窗口筛选与蒸馏实验](wrist_eligibility/README.md)对照三处信号均完整与目标部位可用两种评估范围。

[新手机环境下的动作采集预算](activity_budget/README.md)在固定示范人数和标注窗数下双向比较不同的动作组合。

[陀螺仪触发](gyro_trigger/README.md)和[重力方向投影](gravity_transfer/README.md)分别检验选择性读取传感器和跨库信号表示。早期选题判断见[研究总览](../docs/HAR_研究方向总览.md)。

每个研究问题建一个子目录。把可运行的脚本、相对基线改动的变量、人员划分和运行命令放在一起。结果表和图按实验归档。

既有实现可从 [UCI HAR 基线](../studies/har_cnn_20261126/research/round5/cnn_experiments/) 和 [MotionSense 基线](../studies/har_cnn_20261126/research/round5/motionsense_experiments/) 开始阅读。

## 本地留存的独立研究

下列路径相对于本目录，GitHub 版本只收录说明。

**跨库迁移是否测到了未见过的采集**（`../studies/prompt_cycle_20261130/README.md`）复算真实留一库协议中的同人、同录制和逐点重合，比较配平训练来源后的表现，并以冻结模型检验加速度单位对迁移排名的影响。

**重采样后的三秒钟，在原始记录的哪里？**（`recording_provenance/README.md`）从原始陀螺仪逐窗复原公开基准，量化源时段错配对辅助训练和测试时段排除的影响，并筛选了三条其他路线。

**相同误报次数下的动作检出与确认时延**（[本机历史归档与复现说明](../archives/整理_20261229/legacy_experiments_README.md#fogstar-matched)）在两批共 27 位独立测试人员的公开记录上对比五种规则，并检查时钟起点能否改变排名。**两页研究简报**（归档内 `legacy_experiments/experiments/fogstar_matched/等误报公开队列验证.docx`）

**推理频率与动作确认持续时间**（[本机历史归档与复现说明](../archives/整理_20261229/legacy_experiments_README.md#confirmation-limits)）用 OPPORTUNITY、HAPT 和 Daphnet 的实际预测区分提频带来的额外检查机会、证据跨度变化与错误通知代价。**研究报告**（归档内 `legacy_experiments/experiments/confirmation_limits/Auto_Research_研究汇总报告.docx`）

**同等提前确认率下的漏检**（`matched_early/README.md`）在 S1–S3 选定平滑参数，在 S4 的五段日常活动记录上评价跨人表现。

**全窗平均与末端联合读出**（`readout_policy/README.md`）在同一开发人员上比较五种监督，检查冲突窗口、动作确认时间和漏检。
