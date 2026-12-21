# 复算与证据索引

[训练前约定](protocol.md) · [上轮复核](../review_1785bd2/README.md) · [原始数据来源](../../../data/README.md)

## 数据与人员

| 库 | 对应动作的编号顺序 | 拟合时可供划分的窗 | 外层每个种子累计评分窗 |
|---|---|---:|---:|
| MotionSense | 下楼、上楼、走路、慢跑、站、坐 | 13,952 | 10,709 |
| WISDM 507，手机 A–E | 走路、慢跑、楼梯、坐、站 | 21,357 | 21,407 |
| KU-HAR v5，原始编号 16、15、11、14、0、1 | 下楼、上楼、走路、跑步、站、坐 | 3,684 | 3,684 |

每库单独训练。每次学生只含该折的训练人。测试人员不参加相应内层的教师训练、学生训练和选择。MotionSense 重建加速度使用已发布的 gravity 与 userAcceleration 之和。WISDM [独立切窗审计](../review_1785bd2/acc_only/README.md)只从手机加速度取测评窗，训练数据仍按两流共同覆盖。三库学生只接收三轴加速度。无法从已导出的流确认终端系统关闭陀螺仪后能否提供完全相同的数据。

[KU-HAR 官方 v5](https://data.mendeley.com/datasets/45f952y38r/5)共 18 类、1,945 份录制，说明列出 90 人，原始文件名前缀可读出 89 个不同编号。只纳入六类齐全的 18 个编号。334 段中，1002_L_5 的加速度时间在第 30 和 31 行之间从 17.992 回到 0.007，按预定规则舍去整段，仍有四段同人行走。余下 333 段全部按人分组。加速度已去重力，静态动作与前两库的难度可能不同。数据说明将时间写作毫秒，原文件时间列的相邻中位数为 0.010，站立文件约 6,000 行、跨度约 60，与数据说明的动作时长及约 100 Hz 相符，按秒换算。详见[原始记录审计](results/KU/recordings.csv)和[训练索引](results/KU/train.csv.gz)。

独立的[分组评估预印本，第 3.1.2 节](https://arxiv.org/pdf/2610.23941#page=5)也从原始文件名读到 89 个编号。它使用 18 类、3 秒窗，不能直接比较成绩。KU-HAR 的其他加工版本在此前本地的单位检查研究中使用过。本次从原始数据重建，未用该库的本方案蒸馏成绩设计选择器。18 个六类齐全的编号均在同一套四折交叉验证中轮流评分，不能把四折或六个种子当作新增人群，也不能外推至缺少这些动作的人。

## 训练次数与读表顺序

每库 6 个无序折对 × 3 个种子 × 36 项，合计 1,944 次内层拟合。两套选择及混合选择分别单算，每库各需 288 次内层拟合，候选重叠见[预算表](results/inner_budget.csv)。外层固定比较加上各折选中配置，去重后三库分别 408、414、420 次。另加每库两种梯度路径 × 4 折 × 6 种子，共 144 次。总计 3,330 次学生拟合，不含上轮双库复核。每库原目标重建涉及 14 个树集成，WISDM 的新时间点另复算 4 个参考集成。

所有选择在本轮外测前写入[清单](results/selections.csv)。先读[每折实际成绩](results/decisions.csv)，再读[配对分差](results/contrasts.csv)。此处的训练人宏 F1 按各折的外测人数加权折均值，和外测宏 F1 保持相同折权重。训练原窗的损失分解对每折、每个种子等权，两类量不能直接相除。

## 运行顺序

从仓库根目录运行，使用项目虚拟环境。当前版本为 Windows、Python 3.11.7、PyTorch 2.7.1+cu126、NumPy 1.26.4、pandas 2.3.1、SciPy 1.11.4、scikit-learn 1.2.2。模型用单线程 CPU 训练，按作业并行。以下命令将更新对应的本地结果表和模型。已有结果只核表时，设置路径后运行 verify_choices.py 和 score_policies.py 即可。

```powershell
$s = "studies/kd_joint_20261220/selection"
$python = ".\.venv\Scripts\python.exe"
& $python -B "$s/cohorts.py" KU MOT WISDM
& $python -B "$s/run_selection.py" inner MOT WISDM KU
& $python -B "$s/verify_choices.py"
& $python -B "$s/wisdm_reference.py"
& $python -B "$s/run_selection.py" outer MOT WISDM KU
& $python -B "$s/run_selection.py" route MOT WISDM KU
& $python -B "$s/score_policies.py"
& $python -B "$s/group_reward.py"
& $python -B "$s/bench.py"
& $python -B "$s/ku_cases.py"
& $python -B "$s/run_selection.py" curve KU
& $python -B "$s/figure.py"
```

- [人员与教师](cohorts.py)。每库 4 个排除一折的参考教师、6 个排除两折的外层教师、4 个排除三折的内层教师。六轴窗口各取 64 个统计特征，使用原有 128 棵树的 ExtraTrees。两个开发库要求重训后全部目标数组和训练名单与原归档一致。评分记录见 [MotionSense](../motion_kd/results/teachers.csv)、[WISDM](../motion_kd/capacity/results/WISDM/teachers.csv)、[KU-HAR](results/KU/teachers.csv)。
- [目标与规则](menu.py)。代码后缀 1 为温度 1、权重 25%，后缀 2 为温度 2、权重 50%，区别于原包后缀 25 和 50。LS 后面的数字直接表示百分比。PH2、PG2 对应原包 P50 与上轮新增 Q50。E_PG 和 PG_E 的前后位置分别是编码器、分类头，均采用高档。C 代表 H 和 E 各半。HU、UE、HUE 代表字母所列各项等权。三套 16 选一的列表有重叠，去重后每种训练划分和种子共 36 种配置。初次运行先做原 30 种，再补混合点 6 种，合表时重算并核对原选择不变。复算命令一次完成全部 36 种。每库的 inner.csv.gz 中 h 是外测折，v 是本行内验证折。outer.csv.gz 中 v 为 −1 表示训练，等于 h 表示外测。
- [WISDM 同窗参考](wisdm_reference.py)在原训练池额外复算四个留人教师，先要求旧窗的 21,357 行概率逐值一致。按固定测试时间取窗内陀螺仪，沿用 32 点、150 毫秒最大缺口规则。原表的 paired_row 为 −1，改用 [ref_acc.npz](results/WISDM/ref_acc.npz) 的 reference 和 valid。覆盖 21,268/21,407 窗，全部 48 人五动作齐全。139 个失配均来自首窗的陀螺仪起始缺口。与旧窗起点一致的 2,492 窗六轴和概率逐值相同。参考教师只用于离线分析，选择程序不读此表。
- [拟合与评分](run_selection.py)。内层使用无序排除折对决定随机数。互换 h、v 的两组评估共用完整训练轨迹，在各自指定的共同步数读取。不会把 h 上的成绩用于替 h 选方案。各折模型保存在 results 下对应库的 fold{折}_{种子} 目录。scores.npz 的行对应 evaluation.csv.gz 中 fold 等于该折的原顺序。每个学生仅含部署用 CNN，训练时的教师、真实标签、人员编号和选择器均不进入前向。
- [选择核对](verify_choices.py)从人员层重新汇总所有排名，并复核训练预算。[评分核对](score_policies.py)从原始分类分数重建各人的 F1、NLL 与准确率，校验前两库同名条件及净纠错。结果中 NLL 用自然对数、温度 1。参考 KL 按温度 2 计算，从参考教师到学生，在同窗可比的部分先按人内动作等权。完整分类成绩用全部加速度窗。配对区间条件见[训练前约定](protocol.md)。
- [改判](results/changes.csv.gz)与[逐动作变化](results/act_changes.csv.gz)以名称前项相对后项计算。另做[模仿与改判核对](results/imitation.csv.gz)，方向固定为从 PG2 恢复 E2。same 为首选不变，corrected 和 introduced 分别为改对和改错，both_wrong 为改判后仍错。KL_gain 是每组对整个人 KL 降幅的带符号贡献，四组相加严格还原该人的降幅。计数保留对每个种子的重复判决。参考教师没有给留出人提供训练标签，首选相同无法说明直接模仿了那一次错误。
- [目标分解](group_reward.py)按训练时的人和动作权重在未增强原窗上计算，并核对训练后的模型能否逐值复现外层分数。between、within、cost 分别是组均值项 B、组内项 W 与投影损失代价 C，gain 为 B+W−C，flipped 标记扣去 B 后完整目标的偏好是否翻转。[独立单窗冲突](results/conflicts.csv)按[原推导](../motion_kd/capacity/evidence.md)以高档非真类概率超过真类 0.5 统计，tie 单列。
- 后加的 route 阶段单独存入每库的 route 子目录。U_G 只有编码器接收 U，G_U 只有分类头接收 U。其余部分用 G。两组均在高档训练。复算直接生成包括这两组在内的合表。首次研究在追加之前已完成原三库主评分，随后逐行核对原主表与合表。结果中 encoder、head、interaction 以 PG2 为参照，加 group_ 前缀则以 G2 为参照。两种路由的分解都按另一参数组的两种状态平均。潜在交互只作描述。
- [端点表](results/objective.csv)中 E2、E_PG、PG_E 均与同折同种子的 PG2 比，用 E2 和 PG2 两套损失评价。U2、U_G、G_U 均与 G2 比，用 U2 和 G2 评价。pooled 是 $(U-G)\cdot\Delta z$ 的加权均值。其方向由人员比例决定，大小仍随每窗非真类质量而变。without_pooled 等于 gain 减 pooled。混合更新的模型只在端点上比较这两套损失，混合梯度未必对应一个共同标量损失。
- [KU-HAR 案例](ku_cases.py)将原方向的 18 人、两个选择方案、六个种子的预测和宏 F1 与原表对齐，再对同一批模型统一测试 $(x,-y,-z)$。表中 turned 为 0 表示原始测试，1 表示诊断旋转。original_run_xz 为原始跑步各窗 X 与 Z 序列余弦的中位数。动态动作包括行走、跑步、上下楼。幅值为缩放前每窗三轴全部 300 个数的均方根。按人重复的信号描述只数一次。
- [KU-HAR 训练落差](results/KU/curve.csv.gz)仅重放原来的 87 条内部训练轨迹，不新增独立方案。h 指外折，v 指内验证折，subset 为 train 和 valid。按相同步和角色逐人、逐种子汇总，验证第 600 步与原内层记录一致。重放时间单列在 [curve_cost.csv](results/KU/curve_cost.csv)，未重复计入 3,330 次。
- [部署测量](bench.py)对实际选中模型做全量推理复核。时延单独固定第 0 折、种子 9101，在已经切好的单个 2 秒三轴窗上测量，包含 RMS、派生特征、CNN 和返回首选。GPU 还含主机到设备传输及同步。每模型每设备预热 128 次，5 轮各 512 窗，报告各轮中位数和 P95 的中位数。能耗用 [NVML 的整卡累计毫焦计数器](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)求差再除以调用数，包含显卡背景负载。无支持时留空。传感器、数据采集、系统和手机耗电不在本次测量范围内。

## 独立复核记录

- 补 U_G 与 G_U 后，对照追加前的原表。此前的 90 行配对比较、63 行平均成绩、60 行选择明细以及 216 行端点分解的原有各列均未改变。旧双库中可对应的条件又对齐了 1,152 条 MotionSense 和 864 条 WISDM 逐人逐种子记录。
- 针对 1002，独立核对时直接从原始 ZIP 重建 3,684 窗，按已选模型参数依次执行卷积、批归一化、激活、池化和线性层，用 scikit-learn 核算宏 F1。48 个模型原方向的判决逐一吻合，原方向和旋转后合计 432 行宏 F1 最大绝对差小于 $5\times10^{-14}$。对 1002 纳入的 11 段动态动作，在排序、插值和切窗之前按整段计算 X、Z 轴余弦，11 段全为负。其余人也有个别负值试次，论文中的唯一性只指跑步按人取中位数。
