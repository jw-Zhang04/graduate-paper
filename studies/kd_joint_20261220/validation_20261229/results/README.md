# 第二轮验证数据

[四阶段报告](../REVIEW_20261230.md) · [教师选择](../teacher_lock.csv) · [教师诊断](../teacher_summary.csv) · [计分规则](../STAGE5_SCORING.md)

| 阶段 | 数据 | 逐人逐种子行数 |
|---|---|---:|
| 树教师固定预算 | [四库](fixed/) · [等熵轮换](fixed/rotations.csv) | 28,416 |
| 树教师独立选参 | [四库](performance/) · [352 项选择](performance/locks.csv) | 14,784 |
| 神经教师固定复核 | [KU 与 MotionSense](neural/) · [同人跨教师比较](../review_channels.csv) | 12,096 |

各目录的 levels.csv 为绝对值，contrasts.csv 为配对差值和描述区间，scores_person_seed.csv.gz 为压缩指标明细。width 1、2 对应 6.8K、25K。宏 F1 先在人内平均六颗种子，再按人、按库等权。比例用百分数，差值用百分点。各阶段有人员及模型复用，55,296 行不能当成独立样本。

从明细可复算主表。逐窗分解另需本地 runs 下的原始预测和计分目录，仓库未包含训练缓存、传感器原始数据或权重。
