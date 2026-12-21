# 轻量人体活动识别中，哪些教师信息能跨用户复用？

**三库均未显示稳定的分类增益。** 在同一轻量学生上，允许选择教师监督后，KU-HAR 的平均收益集中在两人，另两库接近持平。固定高强度蒸馏后，减弱教师对不同训练人员的固定偏好，三库平均都能挽回部分损失。两项比较的基准不同。

| 未见人员宏 F1 差值（百分点） | KU-HAR | MotionSense | WISDM |
|---|---:|---:|---:|
| 含教师选项的方案相对硬标签与标签平滑选择，同等学生候选数 | +0.75 | −0.01 | +0.14 |
| 减弱人员偏好相对完整蒸馏，固定温度 2、权重 50% | +0.63 | +0.91 | +1.32 |

[三库研究报告](selection/README.md) · [两项贡献](CONTRIBUTIONS.md) · [研究约定](selection/protocol.md) · [原始数据与复算](selection/reproduce.md) · [差值与区间](selection/results/contrasts.csv) · [主表图](selection/results/comparison.pdf) · [机制图](selection/results/mechanism.pdf)

WISDM 主表用手机加速度独立切出的 21,407 个测试窗。[早期两库复核](review_1785bd2/README.md)的 +1.48 点采用双传感器共同覆盖的窗口。[切窗核对](review_1785bd2/acc_only/README.md)说明了两版差异。

## 证据索引

| 研究问题 | 对应实验 |
|---|---|
| 教师监督通过哪一层影响分类？ | [容量与参数干预](motion_kd/capacity/README.md) · [文献与公式](motion_kd/capacity/evidence.md) |
| 哪些条件会加重分类损失？ | [权重和增强](motion_kd/factors/README.md) · [综述与因素](motion_kd/factors/factors.md) |
| 其他动作会改变走路和上楼的边界吗？ | [跨动作监督](motion_kd/cross_action/README.md) · [净纠错](motion_kd/reliability/README.md) |
| 充分训练后蒸馏还有用吗？ | [MotionSense 配对重训](motion_kd/README.md) |
| 为什么强学生的分类降幅集中在两个人，模仿指标也下降？ | [MotionSense 第二阶段归因与训练干预](motion_kd/causes/README.md) · [按动作分解图](motion_kd/causes/actions.pdf) |
| 只用三轴加速度和动作标签，能把未见人分类做到什么水平？ | [四库精简分折重训与权重](base_ce/compact/README.md) · [五库原始基线](base_ce/README.md) · [UTD 复核](base_ce/split_check/README.md) |
| 真类概率与其他类别分配各有什么作用？ | [同人录制与换分](phase1/README.md) · [更换教师](phase2/README.md) · [恢复顺序](phase2/order/README.md) |
| 早期发现能否迁移？ | [REALDISP 原假设验证](phase3/README.md) · [PAMAP2](external/pamap2/README.md) · [图像任务与复审](review_9b2d8d0/README.md) |
| 固定偏好和片段细节怎样影响模仿？ | [人员与片段分解](phase4/README.md) · [同人复录](phase5/README.md) · [竞争动作随机干预](phase6/README.md) |
| 如何从机制推导方法？ | [固定偏好奖励与投影](phase7/README.md) · [分类边界与净纠错](phase8/README.md) |
| 能否跨数据和学生重复？ | [独立试次与第二种学生](phase9/README.md) · [真实网络一步](phase9/step/README.md) · [复算](phase9/REPRODUCE.md) |

<details>
<summary>早期开发与外部验证（不同学生和划分）</summary>

[统一框架与证明](phase8/FRAMEWORK.md) · [开发结果](phase8/README.md) · [外部验证](phase9/README.md) · [审稿式自审](phase9/REVIEW.md) · [投稿计划](REVIEW_PLAN.md)

**早期行为结果**　按真实训练人员分组，较等规模且匹配目标改动量的随机组更能削弱学生对熟悉人员固定混淆偏好的追随。该行为在 UTD-MHAD 的原 CNN 和第二种轻量学生 GRU 上均复现，分类增量随设置而变。[外部检验与真实 AdamW 单步](phase9/README.md)

**应用判断**　共享方案 H 保留每窗真类概率，其余按真类共享。UTD-MHAD 外部 8 人固定 30 轮的 H−E 为 CNN −0.289、GRU +0.775 个宏 F1 点。原 CNN 未复现预期正方向。MotionSense 的 GRU 在 H 下比只用硬标签低 2.157 点。实际选型须同时保留硬标签基线和完整蒸馏，按人验证。

**原四库开发结果**　六轴教师指导三轴学生，固定 30 轮，61 人先在人内平均教师和种子，再按人等权。共享 H 在七组均值上均超过完整 E，40/61 人提高。概率质量需另评，41/61 人在完整 E 下的负对数似然更低。

| 方法 | 宏 F1 | 相对 E 的变化 |
|---|---:|---:|
| 完整教师 E | 63.866 | — |
| 去掉固定偏好奖励 P | 64.470 | +0.604 |
| 再限制指定竞争动作 Q | 64.465 | +0.599 |
| 共享非真类比例 H | 64.523 | +0.657 |

[总体配对结果](phase8/results/overall.csv) · [分组区间](phase8/results/summary.csv) · [图](phase8/boundary.pdf)。差值以未舍入值计算。P 和 Q 用于验证机制，均未稳定超过 H。四库均属当前算法的开发证据。

**分组重训** [独立复核与配对重训](review_b25eccd/README.md)发现，两库 38 人换次录制后，按真实人员分组比等规模随机分组更能抑制学生追随固定偏好。三库 55 人跨人分类只多 0.088 点，匹配目标 KL 后少 0.095 点。[图](review_b25eccd/grouping.pdf)

</details>

## 历史资料与口径

[上一版审稿记录](history/review_before_phase9.md) · [最初合并建议](history/joint_review.md) · [初期复审与计划](history/initial_plan.md) · [早期复算](review_20261220/README.md) · [UCI HAR 公开配方复现限制](external/har_published/README.md)

初期的 1.40 点是全向量共享 D 相对 E 的四库等权差，第八阶段的 0.657 点是保留逐窗真类概率的 H 相对 E 的人员等权差。两者对应不同实验。视频主表另见[本科 #112](../../docs/本科112_研究贡献.md)。
