# 轻量活动识别中，哪些教师概率需要逐样本保留？

**[两库机制验证｜额外的逐窗分数传给哪一层](motion_kd/capacity/README.md)**　MotionSense 与 WISDM 手机五动作分别训练。固定真类分数，加宽学生后训练拟合更好，高权重下跨人识别的损失仍在。分别控制特征提取和最后分类的监督，检查两条路径及其交互。[文献、公式与最近工作](motion_kd/capacity/evidence.md)

**[多因素排查与整网交互](motion_kd/factors/README.md)**　[8 篇综述和 32 项因素](motion_kd/factors/factors.md)。提高软监督权重使非真类细节的分类代价变大。对增强窗口重新评分可挽回部分损失，同窗多次评分的均值也保留了改善。完整蒸馏仍未稳定超过简单基线。

**[跨动作监督与分类边界](motion_kd/cross_action/README.md)**　走路和上楼的训练目标保持不变，恢复另外四类的逐窗分数仍会改变二者的判别。下楼窗中的两类概率分配在实际单步更新中起作用。整网分类中，走路误报下楼减少，下楼漏报增加。

**[MotionSense 整网干预与净纠错](motion_kd/reliability/README.md)**　复核教师判错与判对两组的监督怎样影响新用户。包含等量训练干预、次选动作检验、分类层梯度复算和整网标签平滑。

[两项贡献](CONTRIBUTIONS.md) · [统一框架与证明](phase8/FRAMEWORK.md) · [开发结果](phase8/README.md) · [外部验证](phase9/README.md) · [审稿式自审](phase9/REVIEW.md) · [投稿计划](REVIEW_PLAN.md)

**[本科第一阶段 · MotionSense 强学生配对重训](motion_kd/README.md)**　训练人员全部录制、四折六种子。完整蒸馏相对硬标签的未见人宏 F1 差为等步数 −0.81 点、各自早停 −0.03 点。恢复其他动作的详细分配后，六个种子均值均更像教师，宏 F1 均下降。以下机制实验使用独立保留的复录和原学生，分开解释。

**当前结论**　按真实训练人员分组，较等规模且匹配目标改动量的随机组更能削弱学生对熟悉人员固定混淆偏好的追随。该行为在 UTD-MHAD 的原 CNN 和第二种轻量学生 GRU 上均复现，分类增量随设置而变。[外部检验与真实 AdamW 单步](phase9/README.md)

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

## 证据索引

| 研究问题 | 对应实验 |
|---|---|
| 为什么强学生的分类降幅集中在两个人，模仿指标也下降？ | [MotionSense 第二阶段归因与训练干预](motion_kd/causes/README.md) · [按动作分解图](motion_kd/causes/actions.pdf) |
| 只用三轴加速度和动作标签，能把未见人分类做到什么水平？ | [四库精简分折重训与权重](base_ce/compact/README.md) · [五库原始基线](base_ce/README.md) · [UTD 复核](base_ce/split_check/README.md) |
| 真类概率与其他类别分配各有什么作用？ | [同人录制与换分](phase1/README.md) · [更换教师](phase2/README.md) · [恢复顺序](phase2/order/README.md) |
| 早期发现能否迁移？ | [REALDISP 原假设验证](phase3/README.md) · [PAMAP2](external/pamap2/README.md) · [图像任务与复审](review_9b2d8d0/README.md) |
| 固定偏好和片段细节怎样影响模仿？ | [人员与片段分解](phase4/README.md) · [同人复录](phase5/README.md) · [竞争动作随机干预](phase6/README.md) |
| 如何从机制推导方法？ | [固定偏好奖励与投影](phase7/README.md) · [分类边界与净纠错](phase8/README.md) |
| 能否跨数据和学生重复？ | [独立试次与第二种学生](phase9/README.md) · [真实网络一步](phase9/step/README.md) · [复算](phase9/REPRODUCE.md) |

## 历史资料与口径

[上一版审稿记录](history/review_before_phase9.md) · [最初合并建议](history/joint_review.md) · [初期复审与计划](history/initial_plan.md) · [早期复算](review_20261220/README.md) · [UCI HAR 公开配方复现限制](external/har_published/README.md)

初期的 1.40 点是全向量共享 D 相对 E 的四库等权差，当前 0.657 点是保留逐窗真类概率的 H 相对 E 的人员等权差。两者对应不同实验。视频主表另见[本科 #112](../../docs/本科112_研究贡献.md)。
