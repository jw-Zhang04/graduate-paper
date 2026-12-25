# 轻量惯性人体活动识别蒸馏实验索引

**[研究框架、两项创新与四项贡献](CONTRIBUTIONS.md)** · [机制证据与反例](mechanism_20261222/README.md) · [数据范围与复算](mechanism_20261222/reproduce.md) · [三库路径交互图](mechanism_20261222/index.html)

## 按问题查证据

| 问题 | 资料 |
|---|---|
| 换成均衡双库训练后，原来两项创新还成立吗？ | [双库关键验证](mixture_20261225/transfer/replication/README.md) · [事先约定](mixture_20261225/transfer/replication/protocol.md) |
| 学生依赖姿态还是动态运动？ | [分量和通道干预](mixture_20261225/transfer/components/README.md) · [单库、双库与过拟合](mixture_20261225/transfer/README.md) |
| 训练和评价各用了多少人、多少窗口？ | [四库训练明细](mixture_20261225/ood/TRAINING.md) · [交互表](mixture_20261225/ood/distribution.html) · [实际抽样三轴对照](mixture_20261225/sampler_p3/README.md) |
| 训练分布与测试环境如何分开评估？ | [同窗角速度置换](mixture_20261225/ood/README.md) · [动作和来源占比](mixture_20261225/target_shift/README.md) · [HARTH](mixture_20261225/harth/README.md) · [PAMAP2](mixture_20261225/placement_test/README.md) |
| 训练时某个库或动作占大多数，六轴教师能否减少误判？ | [四库混合训练、真实抽样与外部验证](mixture_20261225/RESULTS.md) · [研究设计](mixture_20261225/README.md) · [复算口径](mixture_20261225/protocol.md) |
| 六轴教师、三轴学生合理吗？如何区分占比失衡、Non-IID 和域泛化？ | [传感器输入与分布偏移文献调研](OOD_NON_IID.md) |
| 动作、数据集占比和佩戴条件变化时，哪些结论仍成立？ | [比例变化与任意加权的上界](mechanism_20261222/projection/boundary/matched/groups/crossed/composition/README.md) · [REALDISP 佩戴条件核查](phase3/placement/README.md) |
| 同窗影响能否重复，能否重复纠错？ | [R1 本地复核与再次分歧对照](review_r1_20261225/README.md) |
| 统一收缩为何容易改错？ | [固定逐窗难度清除偏好](mechanism_20261222/projection/boundary/matched/groups/crossed/difficulty/README.md) · [错类轮换与主流基线](mechanism_20261222/projection/boundary/matched/groups/crossed/rivals/README.md) |
| 训练早期的纠错能保留吗？ | [训练时段](mechanism_20261222/projection/boundary/matched/groups/crossed/timing/README.md) · [编码器和分类头](mechanism_20261222/projection/boundary/matched/groups/crossed/route/README.md) · [更换参照的独立复算](review_20261224/README.md) |
| 信号分组为何有时领先？该保留哪些人员差异？ | [人员均值与逐窗关系交叉试验、训练预算复核和五类动作](mechanism_20261222/projection/boundary/matched/groups/crossed/README.md) |
| 必须按真人分组吗？相对标签平滑，哪些通用动作受益？ | [等幅分组对照与数学边界](mechanism_20261222/projection/boundary/matched/groups/README.md) · [五类动作与楼梯方向](mechanism_20261222/projection/boundary/matched/groups/actions.md) |
| P2 的保护作用有多少可以用统一减弱监督解释？学生能否在新用户上跟随教师？ | [四库重新分组、等幅训练与逐窗配对检验](mechanism_20261222/projection/boundary/matched/README.md) |
| 四种监督各自在训练人内选步后，逐窗难度和错类关系有多少价值？ | [四库独立选步、同预算分解与动作复核](mechanism_20261222/projection/boundary/selection/README.md) |
| 教师偏好会让学生改判吗？继续训练后结论会变吗？ | [四库 384 条轨迹、最强竞争动作与实际纠错](mechanism_20261222/projection/boundary/README.md) |
| 教师偏好能在新用户上重现吗？加入角速度后学生保留了什么？ | [同熵错类对照、三轴与六轴教师匹配、KU-HAR 角速度恢复](review_9e5f09d/transfer.md) |
| 哪些模块值得保留？模型是否已收敛？ | [模块审查、Guard 与学生分数调整、最优性边界及近期四份外部资料](review_9e5f09d/README.md) |
| 保持 P2 标签，用分类头选择能否超过标签平滑？ | [Guard 四库九种子 +0.066 点，逐库纠错与等强度反例](mechanism_20261222/projection/relations/confidence/README.md) |
| 教师监督让分类头更确信，还是让新用户少判错？ | [四库训练路径、坐站置信度分解和 LS10 换头对照](mechanism_20261222/projection/relations/paths/README.md) |
| 哪些训练动作会改变其他动作的判决？能在训练人中提前选对吗？ | [KU-HAR 与 MotionSense 来源实验、四库筛选](mechanism_20261222/projection/relations/README.md) · [按动作对选择的约束](mechanism_20261222/projection/relations/method.md) |
| 教师知识需要精确配回原窗吗？ | [四库配对与角速度对照](mechanism_20261222/projection/pairing/README.md) · [按动作查看误报和漏报](mechanism_20261222/projection/pairing/index.html) |
| 逐窗保护提高新用户识别了吗？ | [配对重训与净纠错](mechanism_20261222/projection/postmix/retrain/README.md) · [逐库逐动作交互表](mechanism_20261222/projection/postmix/retrain/index.html) |
| 混入硬标签后，能保住难度间距与真类概率吗？ | [最优折线与真实训练流复核](mechanism_20261222/projection/postmix/README.md) · [方差边界与逐窗保护证明](mechanism_20261222/projection/postmix/theory.md) |
| 两步投影何时必要？ | [全局最优性、等价条件与代价](mechanism_20261222/projection/joint/theory.md) · [联合、保序和两步投影的实测比较](mechanism_20261222/projection/joint/README.md) |
| 固定每窗真类后，错类分配本身有用吗？ | [四格检验与等强度候选重命名](mechanism_20261222/projection/joint/use/README.md) · [同人更换教师](mechanism_20261222/projection/joint/use/matched.csv) |
| 跨人员的一步参数更新能否挑出值得保留的知识？ | [实际更新、单独复核与完整重训](mechanism_20261222/projection/cross_update/README.md) · [数学推导与文献](mechanism_20261222/projection/cross_update/method.md) |
| 保持人员均值时，筛选逐窗教师知识能超过标签平滑吗？ | [选择、等量减弱、打乱与无教师对照](mechanism_20261222/projection/selective/README.md) · [最优选择与反例](mechanism_20261222/projection/selective/method.md) |
| 人员均值投影还能怎样改进？ | [两步投影 P2 与同配方对照](mechanism_20261222/projection/README.md) · [固定真类时的下界与两步投影证明](mechanism_20261222/projection/math.md) · [配对结果](mechanism_20261222/projection/effects.csv) |
| 能否保住原纠错、少把对的改错？ | [训练保护、等量减弱与双学生](mechanism_20261222/correction/README.md) · [原定判据](mechanism_20261222/correction/protocol.md) · [换教师的纠错与改错](mechanism_20261222/correction/teachers.csv) |
| 训练响应出现在哪些参数，能否跨录制？ | [同一网络状态](mechanism_20261222/gradient.md) · [分类头与编码器](mechanism_20261222/path/README.md) · [跨录制](mechanism_20261222/transfer/README.md) · [实际改判](mechanism_20261222/transfer/score.md) |
| 如何区分人员差异、窗间变化和配给谁？ | [同步四格](mechanism_20261222/factorial/README.md) · [重新分组](mechanism_20261222/regroup/README.md) · [反向约束](mechanism_20261222/strength/README.md) · [原强度换人](mechanism_20261222/full_strength/README.md) · [早期重排](reviewer_20261222/README.md) |
| 强教师和训练选择能否改变结论？ | [MotionSense 强教师](mechanism_20261222/motion_teacher/README.md) · [六档选步](mechanism_20261222/motion_teacher/budget/README.md) · [标签平滑与解耦蒸馏](mechanism_20261222/motion_teacher/budget/comparators/README.md) · [训练复核](training_check/README.md) |
| 新来源能复现什么？ | [HARBox 双教师与重排](harbox_20261222/README.md) · [跨库配对表](harbox_20261222/results/combined.csv) · [AICOS-HAR](independent_20261222/README.md) · [四库动作分摊](independent_20261222/actions.md) |
| 走路、楼梯与跑步为何互相混淆？ | [三库统一五类](action_triangle/README.md) · [跨动作控制](stairs_control/README.md) · [全动作与切换](action_review/README.md) |
| 换教师后，哪些监督改变了走路和下楼的取舍？ | [双教师判决复核](review_48511f8/README.md) · [真类概率与其余动作比例交叉实验](mechanism_20261222/teacher_mix/README.md) |
| 哪些做法已有先例？ | [文献对照](mechanism_20261222/literature.md) · [方法与反例](reviewer_20261222/mechanisms.md) |
| 训练响应能用来选学生吗？走路误报下楼增加了多少？ | [Dot 与云端审查的独立复核](review_cae01d3/README.md) · [原分组与换组复算](review_cae01d3/results/paired.csv) · [延长训练后的改判](mechanism_20261222/motion_teacher/budget/walk.md) |

## 历次实验怎样改变了判断

不同阶段使用各自的人群、划分、训练预算和统计单位。相同人群的复算和重训不增加样本。“本地”表示资料未公开。

| 研究阶段 | 做过的比较与留下的判断 |
|---|---|
| 轻量模型起点 | [1D CNN](../har_cnn_20261126/README.md)、[六方向先导](../../experiments/exploration_20261127/README.md)、[特征蒸馏](../../experiments/uci_feature_kd/)与[UCI 正式九人测试](../../experiments/uci_kd_thesis/正式测试结果.md)。1,126 参数学生的硬标签、标签平滑、经典蒸馏分别为 89.98、91.07、89.76。九人合并窗口计分，CPU 耗时仅属于这版模型。 |
| 人员覆盖、传感器和场景 | [等时长标注](../../experiments/motionsense_fixed_duration/README.md)从两人扩至四人让两种训练都受益。[两库联合](../../experiments/uci_motion_kd/README.md)扩展佩戴场景，未提升 UCI 蒸馏结果。[示范动作](../../experiments/activity_budget/README.md)、[重力方向](../../experiments/gravity_transfer/README.md)、[按需读取陀螺仪](../../experiments/gyro_trigger/README.md)的收益随场景变化。[单腕切窗](../../experiments/wrist_eligibility/README.md)促成按部署输入确定测试资格。 |
| 早期旁支（本地） | 小旋转增强、少标注和 PAMAP2 多部位教师检验了过拟合与低成本基线。连续识别的末端读出、提前确认、提频、FOG 与误报匹配检验事件级代价。拼接窗追溯、重采样及陀螺仪辅助核验加速度单位检验数据质量。这些实验各有任务和分母，不计入跨人蒸馏复现次数。[前期实验与本地索引](../../experiments/README.md) |
| 视频二分类 | [RLVS、OWF、Hockey Fight](../../docs/112_实验进展.md)比较教师、温度、阈值、轮次、[分档与同档排序](../../experiments/video_kd_pilot/confidence_tiers/student_order/README.md)。[纠正素材重叠后](../../experiments/video_kd_pilot/training_audit_20261212/README.md)，RLVS 完整蒸馏相对硬标签 AUC +0.41 点，宏 F1 +0.18 点。由此开始区分排序、概率损失、改对和改错。 |
| 多分类阶段 1–4 | [USC-HAD 与 MotionSense](phase1/README.md)、[换教师](phase2/README.md)、[REALDISP](phase3/README.md)、[PAMAP2](external/pamap2/README.md)分开真类置信度与错误动作分配。[四库七个条件](phase4/README.md)从共享比例 H 恢复到完整教师 E，模仿均增强，宏 F1 均值均下降，61 人等权 −0.657 点。早期 [D−E 的 +1.40 点](history/joint_review.md)使用另一组库和库等权。 |
| 外部反例与复现 | [MNIST](external/mnist/README.md)逐样本分配有分类价值，[CIFAR-10](external/cifar10/README.md)平均只增 0.04 点。[公开 HAR 配方](external/har_published/README.md)重估批归一化统计量后分数提高，仍未重现原增益。因而收窄到跨人惯性识别。 |
| 阶段 5–8 | [熟悉人员复录](phase5/README.md)、[竞争动作干预](phase6/README.md)、[损失分解](phase7/README.md)与[投影及判决边界](phase8/FRAMEWORK.md)形成两项贡献的原型。在 P 上限制指定竞争者得到 Q，实际最强竞争者仍会变。 |
| 阶段 9 与独立试次 | [真实分组相对匹配随机组](review_b25eccd/README.md)在 [UTD-MHAD](phase9/README.md) 的 CNN 和 GRU 上均让同一批 8/8 人的偏好响应降低，未见人 F1 分别 +0.940、+0.010 点。[单步更新](phase9/step/README.md)中 Q 相对 P 对指定对手 78/78 条轨迹改善，换实际最强对手仅 18/78。 |
| 重建基线与定位失效 | [四库精简重训](base_ce/compact/README.md)把硬标签从 70.41 提至 71.77。[MotionSense 重训](motion_kd/README.md)中完整蒸馏相对硬标签等步数 −0.81 点，各自早停 −0.03 点。[两人归因](motion_kd/causes/README.md)发现模仿指标和新增错误可由不同动作主导。 |
| 原窗机制与选型 | [容量和路径](motion_kd/capacity/README.md)、[温度、权重与评分时机](motion_kd/factors/README.md)、[错窗](motion_kd/reliability/README.md)和[跨动作干预](motion_kd/cross_action/README.md)表明，只削弱教师错窗不够。[三库同预算选择](selection/README.md)相对无教师选择为 +0.75、−0.01、+0.14 点。首库收益集中于两人。[WISDM 切窗复核](review_1785bd2/acc_only/README.md)改为仅凭加速度确定测试窗。 |
| 动作与录制 | [原生类别及切换](action_review/README.md)区分短暂起步漏检和类别混淆。[方向与切换](wisdm_direction/README.md)和强教师楼梯干预表明，同一动作的得失会因对手和库而异。 |
| 同步增强与新人群 | [同步评分与选步](reviewer_20261222/README.md)减轻评分错位。AICOS-HAR 的 22 人中 14 人恢复组均后下降。[HARBox](harbox_20261222/cohort.md)拟合前排除重复涉及的 16 个编号，留 92 个编号、11,426 窗。深度教师只高于全训练人学生 1.028 点，未过预定 2 点门槛。 |
| 对应关系与网络路径 | [自由解](mechanism_20261222/geometry.md)和受限网络路径分开了训练目标本身的性质与共享参数的响应。训练响应稳定，分类代价有条件。 |
| 教师与动作 | 交叉替换分开了真类概率和其余动作的比例。走路误报下楼和下楼召回能同时上升。 |
| 保护已有判断 | 投影学生较完整蒸馏减少了对硬标签学生正确判断的破坏。定向保护未胜过等量减弱。双学生保住更多原纠错，平均宏 F1 仍未超过投影。 |

<details>
<summary>展开原窗三库主表、早期对照与复算入口</summary>

原窗评分与后期同步增强分开。下表第二行采用投影减完整的方向，后期 E−P 方向相反。

| 未见人员宏 F1 差值（百分点） | KU-HAR | MotionSense | WISDM |
|---|---:|---:|---:|
| 含教师选项的方案相对硬标签与标签平滑选择，同等学生候选数 | +0.75 | −0.01 | +0.14 |
| 减弱人员偏好相对完整蒸馏，固定温度 2、权重 50% | +0.63 | +0.91 | +1.32 |

[三库研究报告](selection/README.md) · [研究约定](selection/protocol.md) · [原始数据与复算](selection/reproduce.md) · [差值与区间](selection/results/contrasts.csv) · [主表图](selection/results/comparison.pdf) · [机制图](selection/results/mechanism.pdf)

WISDM 主表用手机加速度独立切出的 21,407 个测试窗。[早期两库复核](review_1785bd2/README.md)的 +1.48 点采用双传感器共同覆盖的窗口。[切窗核对](review_1785bd2/acc_only/README.md)说明了两版差异。

补充材料按原阶段保留。

- [五库硬标签](base_ce/README.md) · [UTD 划分](base_ce/split_check/README.md) · [参数干预](motion_kd/capacity/evidence.md) · [蒸馏因素](motion_kd/factors/factors.md) · [分动作归因图](motion_kd/causes/actions.pdf)
- [判决边界与净纠错](phase8/README.md) · [阶段九复算](phase9/REPRODUCE.md)

[第八阶段总表](phase8/results/overall.csv) · [分组区间](phase8/results/summary.csv) · [判决边界](phase8/boundary.pdf) · [第九阶段自审](phase9/REVIEW.md) · [当时的复审计划](REVIEW_PLAN.md) · [分组重训](review_b25eccd/grouping.pdf)

原四库 61 人中，H 比 E 宏 F1 高的有 40 人，E 概率损失更低的有 41 人。P、Q 未稳定超过 H。真实分组较等规模随机组更能削弱偏好响应，三库 55 人分类只多 0.088 点，匹配目标 KL 后少 0.095 点。

</details>

<details>
<summary>展开原始视频与第九阶段的固定 30 轮主表</summary>

CE 只使用硬标签。D 按真类共享整个教师概率，H 保留每个样本的真类概率并按真类共享其余分配比例，E 用完整逐样本监督。二分类只有一个对手，给定真类概率后 H 与 E 相同。视频的 D 按视图分别建表，高低分档是另一项干预。下表固定 30 轮，差值用未舍入值计算。分解受[恢复顺序](phase2/order/README.md)影响，各行只在内部配对。

| 数据与学生 | CE | D | H | E | D−CE | H−D | E−H |
|---|---:|---:|---:|---:|---:|---:|---:|
| [RLVS 视频](../../experiments/video_kd_pilot/training_audit_20261212/results/corrected/shared_means.csv) | 75.983 | 76.227 | 同 E | 76.158 | +0.245 | −0.070 | 无自由度 |
| [MotionSense · CNN](phase9/results/MOT/CNN/levels.csv) | 80.802 | 81.039 | 82.130 | 81.422 | +0.237 | +1.091 | −0.708 |
| [MotionSense · GRU](phase9/results/MOT/GRU/levels.csv) | 81.665 | 79.032 | 79.508 | 78.861 | −2.634 | +0.477 | −0.647 |
| [UTD-MHAD · CNN](phase9/results/UTD/CNN/levels.csv) | 63.696 | 64.466 | 65.062 | 65.351 | +0.770 | +0.597 | +0.289 |
| [UTD-MHAD · GRU](phase9/results/UTD/GRU/levels.csv) | 51.053 | 53.030 | 53.215 | 52.439 | +1.977 | +0.184 | −0.775 |

- **视频**　[硬标签与完整蒸馏](../../experiments/video_kd_pilot/training_audit_20261212/results/corrected/means_primary.csv)使用 924 条开发片、54 个素材组、五套四折、12 个种子，每种方法 240 个模型等权。E 相对 CE 高 0.18 点，相对 D 低 0.07 点。后一个比较中，AUC 增量几乎全部来自两片默认判决都未改变的片对。55,440 次重复判断中纠正 2,242 次，新增 2,308 次错误。[片对复算](video_pairs.csv)
- **多分类**　表中列全[第九阶段](phase9/README.md)的四个固定轮次组合。六轴教师指导只看三轴加速度的学生。MotionSense 24 人用于开发，UTD-MHAD 8 人用于外部检验。同一人先平均种子，再按人等权，两种架构复用同一批人。
- **先保留真类概率，再恢复其他动作的分配**　从 D 到 H，四组平均宏 F1 都升高，MotionSense 两种学生各有 18/24 人提高，UTD 各有 6/8 人提高。四个按人配对的 95% 描述区间均跨零。从 H 到 E，四组的非真类条件余弦都提高，三组宏 F1 下降。UTD 的 CNN 两项同时提高。MotionSense 的 GRU 即使选 H 也落后 CE 2.157 点。[开发库 CNN](phase9/results/MOT/CNN/summary.csv) · [GRU](phase9/results/MOT/GRU/summary.csv) · [外部 CNN](phase9/results/UTD/CNN/summary.csv) · [GRU](phase9/results/UTD/GRU/summary.csv)

</details>

## 历史记录与外部复核

[上一版审稿记录](history/review_before_phase9.md) · [最初合并建议](history/joint_review.md) · [初期复审与计划](history/initial_plan.md) · [UCI HAR 公开配方复现限制](external/har_published/README.md)

[初始复核](review_20261220/README.md)、[图像复审](review_9b2d8d0/README.md)、[错窗复审](review_64d687d/README.md)、[盲审复核](review_blind/README.md)、[运行差异](review_1785bd2/runtime/README.md)、[原窗主表](review_7d3a564/README.md)和[同步实验复核](review_cae01d3/README.md)。 早期视频资料见[原本科 #112 方案](../../docs/本科112_研究贡献.md)。
