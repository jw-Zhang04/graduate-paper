# 正反向实验的复算与文件说明

下列模型与逐窗数组路径指本地重训产物，仓库保留汇总和逐人数据。

[返回实验](README.md) · [训练前约定](protocol.md) · [原三库数据与环境](../selection/reproduce.md)

在仓库根目录用 PowerShell 执行。下列脚本只读原实验和输入，运行时会写入本目录 results 下的同名结果。需要保留本轮输出时，请另存后再重跑。已有轨迹和逐人表时可从 direction_results.py 开始。不要用 Python 的 -O 模式，程序用断言核对一致性。

~~~powershell
$p = "studies/kd_joint_20261220/wisdm_direction"
$python = ".\.venv\Scripts\python.exe"
& $python -B "$p/fit_direction.py"
& $python -B "$p/measure.py"
& $python -B "$p/direction_results.py"
& $python -B "$p/jog.py"
& $python -B "$p/halves.py"
& $python -B "$p/loss_path.py"
& $python -B "$p/timing.py"
& $python -B "$p/timing_results.py"
& $python -B "$p/withdrawal.py"
& $python -B "$p/source.py"
& $python -B "$p/figure.py"
~~~

## 训练和读取

- [fit_direction.py](fit_direction.py) 读取 WISDM 原始流、人员表与既有交叉拟合目标，重建并核对评分教师的人员清单。每一对外折和种子共享一次初始化规则、600 个批、增强和 Dropout 随机数。先复现折 0、种子 9101 的足量 U_G，正式作业中复现全部 24 个 G2。重放核对所有参数、缓冲量和留出 logits。任一不符即停止。
- [targets.csv](results/targets.csv) 每行对应外折、打分折与训练动作。scale 为组内统一系数。raw_sq 和 scaled_sq 是按人、动作等权的目标差平方和贡献，跨折求和再取比值的平方根，即保留的 RMS 比例。
- [replay.csv](results/replay.csv) 记录 24 组 × 14 个实际训练批。symmetry_error 为正负两支相对 G2 额外梯度之和的范数除以正向额外梯度范数。检查相同的更新前输出、更新后分类头、BN 运行统计和首次更新的逐参数一致性。
- `results/paths/` 每折每种子一份 PyTorch 状态。G2、Plus_G、Minus_G 保存初始状态与各读点，step_Plus_G、step_Minus_G 为只在最后一次更新时从 G2 分出的临时模型。before 是该步更新前 G2 的模型，batch_v 是同批两个特征层负梯度之差的一半。中间临时分支不继续训练。未保存可续训的优化器状态。
- [measure.py](measure.py) 使用原训练人原窗和独立切分的留出加速度窗。以评估模式计算硬标签交叉熵及分类间隔。训练人每人进入三套外折，留出人只有一套。人员内五类等权。预测和得分均按原人员表的行序恢复，G2 的终点训练人、留出人逐人宏 F1 与原表核对。
- `results/predictions/` 每折每种子一份测试分数。键形如 Plus_G_600，行序由[原评分索引](../selection/results/WISDM/evaluation.csv.gz)按 fold 过滤得到。保存整段训练三组的各个读点。临时一步的参数在 paths，汇总结果在 people。

## 指标与分母

| 文件 | 说明 |
|---|---|
| [people.csv.gz](results/people.csv.gz) | side 区分训练人与留出人。F1 为宏 F1 点，recall 为平均召回百分点，CE 为按人和动作等权的原窗硬标签交叉熵，margin 为真类分数减最强非真类分数，response 为训练窗的方向内积。 |
| [levels.csv](results/levels.csv) · [differences.csv](results/differences.csv) | 各读点三组和两条临时分支的均值及配对差。up、down 为该读点宏 F1 提高和下降人数。CE_lower_runs 为 24 组中该侧平均 CE 降低的组数。 |
| [contrasts.csv](results/contrasts.csv) · [individual.csv](results/individual.csv) | 主要比较、均值、中位数、人数、各折与种子均值及个人差值。symmetric 为两端分数均值减中点，描述非线性，不等于识别了剂量的因果效应。 |
| [local.csv](results/local.csv) · [local_means.csv](results/local_means.csv) | from_step 为起点。0、24、49、…、599 后各测一次真实更新，600 只看冻结状态。详见下文。 |
| [action_by_person.csv.gz](results/action_by_person.csv.gz) · [actions.csv](results/actions.csv) | 按真实动作分行。前者的 to_* 是原始次数，后者是以该人该动作窗数为分母再平均的百分比。F1 同时计入其他动作的误报。jog_gap 为真类分数减慢跑分数，真实慢跑时恒为 0。 |
| [action_contrasts.csv](results/action_contrasts.csv) | 正向减反向。按人和配对种子重抽各动作的召回、间隔、类别 F1 和按真实窗分摊的总分贡献。各区间单独计算，不用于多指标显著性筛选。 |
| [events_by_person.csv.gz](results/events_by_person.csv.gz) · [events.csv](results/events.csv) | 按真实窗口汇总宏 F1 点贡献 credit。改对 fix，改错 harm，错换错 switch。lasting 要求 450、500、550、600 步均满足同一改对或改错条件，未要求错误标签相同。事后按是否从慢跑改到其他类或反向改为慢跑，拆成 jog_change_credit 和 other_credit，两列相加还原 credit。 |
| [flows.csv](results/flows.csv) | 每个读点的改判次数。correct_to_jog 为从判对变成误报慢跑，jog_to_correct 为反向。wrong_to_jog 与 jog_to_wrong 只计两边都错且更换错误类别的情况。 |
| [jog_counts.csv](results/jog_counts.csv) · [逐人表](results/jog_by_person.csv.gz) | 事后离线分析，TP、FP、calls 为六种子累加次数，recall、jog_f1 是按人平均的点差。number 与 rank 两项之和还原实际总差。 |
| [jog_metrics.csv.gz](results/jog_metrics.csv.gz) · [jog_contrasts.csv](results/jog_contrasts.csv) | 慢跑对其余动作的逐人 AUC、各真实动作报为慢跑的比例，以及在 21,268 个有离线参考的窗口上计算的温度 2 KL。KL_gain 为后组 KL 减前组 KL，正值表示前组更接近参考。 |
| [halves.csv](results/halves.csv) · [half_alignment.csv](results/half_alignment.csv) | 事后检查同一段记录的前后两半。excess、other_mass、CE、G2 取自一半，margin 和 calls 取自另一半。此处 CE、G2 是两组学生在原始尺度上的慢跑间隔。 |
| [loss_path.csv](results/loss_path.csv) · [state_gradients.csv](results/state_gradients.csv) | 事后把各组相对 G2 的硬标签损失差按输出分解。另在三个各自训练到的模型上计算原窗方向内积和余弦。 |

### 局部与累计的区别

在同一个 G2 起点上，仅取特征层。scaled、full 是完整训练原窗、关闭随机增强和 Dropout、BN 固定时的额外负梯度，分别对应缩放和原始人员差异。batch 是实际增强训练批、训练模式的正负两支负梯度半差。adam 是一步之后两支实际参数半差。adam_plus、adam_minus 是各支单步参数减去同一 G2 更新。ce_dot 取上面各向量与该起点原窗硬标签损失梯度的内积，ce_cos 为余弦，scaled_cos 为与 scaled 的余弦。

local_means 中的 actual_plus、actual_minus 列的是实际走完这一步后，相对同一步 G2 的原窗 CE 差，actual_half 是正向减反向的一半，沿用 ce_dot 列存储。真实损失差包含有限步长和 BN 状态变化。ce_down 为小于零的组数。固定时点和不同种子共享训练人，不能将其当成独立样本。单步结果不对最终决策作因果分摊。

### 慢跑报出次数与排序

[jog.py](jog.py) 用慢跑 logit 减最强其他动作 logit 排序。先核实分数大于零与原慢跑判决完全一致。每一对学生在各自原来的慢跑报出次数下交换排序，再在各自排序下交换报出次数。对两种替换顺序平均，即得到 rank 和 number。按同一外折、种子固定总次数时，允许报出次数在 12 人之间重新分配。按人、种子固定时，每个人的次数都保持。两种口径的排序解释不同。人工调整不需要真实标签，但要读同批留出分数及另一套模型的报出量。它只用于诊断，不能作为部署结果或调参策略。

### 同段前后核对

[halves.py](halves.py) 沿每人每个真实动作的时间顺序等分窗口。先取前半段的教师分数与控制量，和后半段正向减反向的模型变化配对，再反过来。每次只在同一外折、同一动作、同一来源半段内计算。离线六轴参考使用 [ref_acc.npz](../selection/results/WISDM/ref_acc.npz) 中有效的对齐窗，每半至少有 38 窗。学生读该半段所有评分窗。教师倾向定义为

$$
e_u=\bar q_{u,j}-(1-\bar q_{u,y})
\frac{\sum_v\bar q_{v,j}}{\sum_v(1-\bar q_{v,y})}.
$$

其中 $j$ 为慢跑，$y$ 为走路或楼梯。该量比较教师给慢跑的概率和按同组共享比例应给的概率。每人先取平均，各人等权。每个 12 人组内转为秩再中心化，然后把四折、两个来源方向合并算相关。随机种子 22122026，50,000 次折内置换，把每个人的两个方向、两个动作一起打乱。null_lo 和 null_hi 是打乱后相关的中间 95% 范围。未对多个探索量校正。first_to_last、last_to_first 分开方向。h0 至 h3 为各折相关是否为正。

control_ce、plus_mass、plus_g2 依次在来源半段加入硬标签学生的慢跑间隔、参考教师的非真类总概率及共享学生的慢跑间隔。对两侧秩分别线性回归，再对残差算相关。未给这些事后调整值算校正后的显著性。每人的两半来自同一采集，动作习惯、手机状态、相邻时间信息等均可能共同影响两侧。

### 交叉熵分解

[loss_path.py](loss_path.py) 在原窗上固定 BN，关闭增强和 Dropout。以同一时点共享学生的输出 $z_G$ 为参照，令 $p=\mathrm{softmax}(z)$，$e_y$ 为标签向量。逐窗恒有

$$
\mathrm{CE}(z_a,y)-\mathrm{CE}(z_G,y)
=(p_G-e_y)^\top(z_a-z_G)+D_\mathrm{KL}(p_G\Vert p_a).
$$

第一项量化相对共享组实际输出变化在硬标签损失上的一阶作用。第二项是非负的剩余项，使用学生温度 1，不涉及参考教师。逐窗核对恒等式，按人及动作等权后与原表的 CE 差核对。更换参照点会改变两项。state_gradients 则把网络固定在各自轨迹的实际状态，求特征层方向和该模型硬标签梯度的关系。输出差的一阶项与参数梯度内积计量对象不同。

### 补充的中点切换

详见[补充约定](timing_protocol.md)。[timing.py](timing.py) 读取首轮快照并重新计算三条完整轨迹以恢复第 300 步的 AdamW 及学习率状态。每个折和种子复制出四支续训。每次先核对原路径所有既有快照，再核对同一起点第 301 步的分类头和 BN 统计。`results/switch/` 每份模型文件只多存第 301 步的三组原轨迹和四支续训的四个读点，以元组（分支名，训练步数）作键。

- [timing_people.csv.gz](results/timing_people.csv.gz) 与 [timing_levels.csv](results/timing_levels.csv) 分别保存各读点的逐人数据与均值。G、P、M 分别为共享、正向、反向。箭头前后是两个 300 步区间。walk_jog 和 stairs_jog 分母分别是走路与楼梯，jog_recall 分母是真慢跑。response 均沿同一个正向向量读取。
- [timing_results.py](timing_results.py) 计算[训练差](results/timing_train.csv)和[第 600 步留出差](results/timing_test.csv)。以 P 为例，late 是 G→P 减 G→G，early 是 P→G 减 G→G，keep 是 P→P 减 P→G，both 是 P→P 减 G→G，interaction 为 keep 减 late。M 同理。P-M 比较对应时段的两个方向。CE_down、F1_down 均按 24 个折与种子组合记。留出差按 48 人计算，并核对全程正反向四项指标的均值、区间和人数与首轮一致。
- P-M_late_minus_early 是事后直接计算的配对差，即（G→P 减 G→M）减（P→G 减 M→G）。[withdrawal.py](withdrawal.py) 在读到中点切换结果后，另按同窗核算撤去正向监督的纠错。此处正值为 P→G 优于 P→P，与 P_keep 符号相反。G→G 是判断原来是否正确的第三组参照。
- [withdrawal.csv](results/withdrawal.csv) 与 [逐人表](results/withdrawal_by_person.csv.gz) 中，original_harm 为 G→G 正确且 P→P 错误，restored 为其中 P→G 改对的判决。new_fix 为 G→G、P→P 都错而 P→G 改对。lost_gain 为 G→G 错、P→P 对、P→G 又错，new_harm 为 G→G、P→P 都对而 P→G 改错。switch 为撤去前后都错且更换错误类别。mean、low、high 是分摊到各真实动作的宏 F1 点差和区间。

### 按训练动作拆分来源

[source.py](source.py) 执行[来源约定](source_protocol.md)。此处四种条件共用前 300 步正向训练的历史。保存在 `results/sources/` 的 S 和 O 是两种新增第 600 步模型。P 与 G 直接核对原路径和切换路径的存档。只对训练数据按真实动作切换监督，留出人模型直接预测五类。

[逐人表](results/source_people.csv.gz) 每个条件各有 48 人 × 6 种子。[比较表](results/source_contrasts.csv) 中，stairs 和 others 分别取恢复楼梯监督和恢复其余动作监督在两种背景上的均值，interaction 为相互影响。O−S 直接比较两个来源，等于 others 减 stairs。这里按输入给训练的监督来源命名。指标列 stairs_recall、stairs_jog、stairs_walk 都以留出人真实楼梯窗为分母，分别是召回、误报慢跑、误报走路。不同于 withdrawal 按留出窗分摊总分的定义。

### 本次使用与核对

本机项目环境，CPU 六个单线程训练作业并行。新增独立条件包括 48 条 600 步轨迹，96 条时段切换和 48 条动作来源切换的 300 步续训。共享起点与用户，不能合并当成 192 个独立重复。已有轨迹重放、验证重跑及临时单步不计入新条件。原始数据与旧实验只读。

除程序内的断言，本轮另用原始加速度重新切窗，按模型存档直接推理，用 scikit-learn 的逐人宏 F1 和独立的分类计数核对终点。首轮检查 G、P、M 和足量 U_G，切换检查四个新增分支。来源实验的 G、P、S、O 也分别核对，四组每次各有 288 条逐人记录。时段重放在 350、450、600 步共核对 10,368 条训练人和留出人记录。来源实验第一次在汇总核对处遇到行序差异，已统一按折、人员、种子排序。

修正排序后从头重跑来源实验，48 个新增终点的所有模型参数、BN 运行统计与首次保存值逐项相同。四组各 288 条，合计 1,152 条逐人结果与原始加速度独立复算吻合。
