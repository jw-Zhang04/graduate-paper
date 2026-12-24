# 哪些蒸馏模块值得保留，哪些优化已经收敛？

2026-12-24 · [基线 9e5f09dc](https://github.com/jw-Zhang04/graduate-paper/commit/9e5f09dc5c821e39f3e535f6f9788eec981448a7) · [两项贡献](../CONTRIBUTIONS.md) · [复算程序](audit.py)

后续[教师偏好与识别收益](transfer.md)复核 HAR_Transfer_Audit.zip 与 Dot 的反馈，补充同熵错类置换、三轴与六轴匹配分解、KU-HAR 角速度回归。与下文九种子 Guard 审查分开计分。

**审查建议**　保留人员与逐窗知识的控制方法、训练路径及跨人判决分析。Guard 降为有对照的应用案例。实际训练优先以标签平滑 LS10 作基准。对外测新人识别有增量、对某个数学目标最优、对解释现象有用，三者应分别举证。

## 一　去掉 Guard 的选择环节，损失多少？

Full 与 Guard 读取相同的 LS10 主网特征和 P2 头。Full 接受整个头的输出，Guard 只保留选定的动作分数变化。移除选择时应首先比较二者。相对于 LS10 的差还包括引入 P2 头的影响。

| 方法 | 宏 F1 | 相对 LS10 | 等动作比例下的增益 | 纠错占全部窗 | 破坏占全部窗 | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| LS10 | 81.3699 | — | — | — | — | 0.517100 |
| Full | 81.4028 | +0.0329 | +0.0352 | 0.1058% | 0.0866% | 0.514591 |
| Guard | 81.4359 | +0.0660 | +0.0618 | 0.1264% | 0.0742% | 0.514236 |
| EdgesRMS | 81.4362 | +0.0663 | +0.0446 | 0.1473% | 0.0714% | 0.511474 |
| BiasRisk | 81.4383 | +0.0684 | +0.0352 | 0.1639% | 0.0803% | 0.515127 |
| Bias | 81.8720 | +0.5021 | +0.0034 | 1.9118% | 1.0533% | 0.500974 |
| BiasGuard | 81.8891 | +0.5191 | +0.0152 | 1.9651% | 1.0912% | 0.498539 |

[四库分表](levels.csv) · [配对差、人数及区间](comparisons.csv) · [原实验和预先约定](../mechanism_20261222/projection/relations/confidence/README.md)

四库各自训练，112 人、九种子、344,403 个窗与种子组合。先对每人的各个种子等权，再在库内等人、库间等权。宏 F1 为百分制。等动作比例在每人每种子的混淆矩阵内按真实动作逐行归一化，再算宏 F1，没有重新训练。原错改对、原对改错均相对 LS10。区间用仓库的配对人员和种子重抽 25,000 次，固定训练与划分。重抽顺序与外部报告不同，区间末位会不同。外测人员多次复用。

- **选择有局部作用。** 在同轨迹下 Guard 比 Full 高 0.0331 点，四库均正，60 人提高、39 人下降、13 人持平。95% 描述区间 [−0.018, +0.082]。原六种子差 +0.0475，冻结后新三种子差 +0.0044。与原实验同强度统一缩小教师增量的 Dose 相比高 0.0546 点。不能将 Guard 比 LS10 高出的全部 0.0660 点计为门控贡献。
- **教师提供的逐窗方向仍缺少独立优势。** EdgesRMS 用 LS10 自身的动作对分数差决定调整方向。Guard 减它的宏 F1 为 −0.00028 点 [−0.065, +0.071]。Guard 在 KU-HAR、WISDM、AICOS-HAR 分别高 0.0688、0.0033、0.0111 点，在 MotionSense 低 0.0844 点。按人比较 44 胜、59 负、9 平。EdgesRMS 在四库均有更低的未校温 NLL，94/112 人更低。差值接近零不证明等效，平均分接近也不表示改对了相同的窗。
- **普通偏置有收益也有代价。** Bias 改错约为 Guard 的 14 倍。固定同一偏置再加 Guard，宏 F1 增量 +0.0171 点 [−0.029, +0.075]，49 胜、51 负、12 平。NLL 降低 0.002435。等比例后 Guard 相对 EdgesRMS 仍有 +0.0172 点 [−0.046, +0.089]，属于评估敏感性，尚未检验部署分布变化。
- **纠错重合受调整幅度影响。** 在 LS10 答错而 Guard 答对的 444 条窗与种子记录中，Bias 同时答对 317 条，BiasRisk 同时答对 234 条。先按上文口径汇总两者共同纠错占全部窗的比例，再除以 Guard 纠错比例，分别为 71.87% 和 52.28%。同一物理窗口可跨种子计入多次。

### 这些对照拿掉了什么

令列向量 z 为 LS10 分数，d 为 Full 减 z，B 每行给出一对动作的单位向量之差，M(c) = Bᵀ diag(c) B / K。各折只用外测人以外的内层预测，在 LS10 原对、原错两组中最小化较大的平均 NLL 增量。

- Guard 的增量为 M(g)d，g 在 [0,1]。Edges 原方向为 M(e)z，e 在 [−1,1]。二者的方向来源与系数范围均有差异。EdgesRMS 再用**内层**两者增量的加权均方根之比缩放 Edges。它仍借用了 Guard 的强度，不能称为全流程无教师。它也不同于原实验中使用教师逐对斜率的 Scale。
- Bias 学每类一个常数，原始约束为 [−1,1]，不需要教师。BiasRisk 沿同一方向缩小，使用各折 Guard 的内层破坏预算。外测强度和破坏率均不强行匹配。BiasGuard 直接将同一组 Bias 加在 Guard 上。
- 原始 Edges、Bias 和 Guard 各自的凸目标都核对了切平面下界。缩放后的对照和两者相加不继承这些最优性证书。

## 二　谁有全局最优依据？

| 对象 | 证据及边界 |
|---|---|
| [P2 数学投影](../mechanism_20261222/projection/joint/theory.md) | 混入硬标签前，给定人员动作均值及组内总量相对赔率等约束，有唯一最小 KL 解。外层均值残差小于 2.7×10⁻⁸ 是可行性检查。 |
| [Guard 系数](inner.csv) | 固定内层分数、分组与可行域，16 折最大目标值与下界差 2.38×10⁻¹² nat 以内。该保证只针对两组的最坏 NLL 增量。 |
| [独立诊断头 probe](../mechanism_20261222/projection/relations/paths/fit_paths.py) | 最终特征冻结后用 LS10 重拟合，含偏置的二次正则使目标强凸。主路径 456 行与 LS10 对照 96 行的梯度范数均低于 10⁻⁷。 |
| [Full 与主网](../mechanism_20261222/projection/relations/confidence/collect.py) | Full 用 AdamW 逐步回放训练过程中变化的特征，未检验全量目标终点梯度。LS10 和端到端 P2 的 CNN 采用固定训练步数，缺少驻点、局部极小或全局最优证据。 |
| 教师 | Guard 使用 [128 棵 ExtraTrees](../mechanism_20261222/projection/pairing/sensors/fit_acc.py)，没有按训练轮数收敛的神经网络曲线。另一个 [MotionSense 深度教师实验](../mechanism_20261222/motion_teacher/README.md)中，单成员第 10 到 15 遍训练 F1 从 99.03 升至 99.52，排除人员 F1 从 92.17 降至 91.26。 |

**同一内层数据就能构造反例。** AICOS-HAR 外折编号 1 的内层 Guard 宏 F1 为 66.231，全开为 66.532。编号 2 的 Guard 为 69.440，全关为 69.591。全开和全关都是合法参数。这两例直接排除该折同时达到最优宏 F1 的说法。没有用这些结果回选系数。

[训练中点和终点](endpoints.csv)是未增强窗口的逐人平均准确率。按每折实际训练或留出人数加权。LS10 是 Guard 的主干，单独的 Guard 和 Full 没有中点曲线。

| 库 | LS10 留人，九种子 | P2 留人，原六种子 | P2 训练升而留人降 |
|---|---:|---:|---:|
| KU-HAR | 80.12 → 82.45 | 80.37 → 82.18 | 7/24 |
| MotionSense | 88.67 → 91.00 | 88.67 → 90.63 | 3/24 |
| WISDM | 84.95 → 85.63 | 84.45 → 85.78 | 7/24 |
| AICOS-HAR | 74.59 → 74.87 | 74.60 → 74.57 | 12/24 |

AICOS-HAR 的 P2 训练准确率从 91.90 升至 94.56，留人端略退，后期过拟合风险最高。LS10 有 42/144 个折与种子组合留人下降。仅有两个读点，无从确定末段斜率。MotionSense 的内层 Guard 一律 600 步，外层按历史硬标签选择 400、600、350、300 步。此前[独立六档选步](../mechanism_20261222/motion_teacher/budget/comparators/README.md)适用于另一轮训练，不能把两个实验的差额全归给步数。

[后续独立选步](../mechanism_20261222/projection/boundary/selection/README.md)已比较 LS10、C、P2 和 RotP 在相同候选预算下的表现。[人员划分与训练预算交叉复核](../mechanism_20261222/projection/boundary/matched/groups/crossed/README.md)进一步检验了分组结果对训练长度的敏感性。上述结论不涉及 Guard 自身的最佳终点。

## 三　模块取舍

| 模块 | 建议 | 证据 |
|---|---|---|
| [人员均值 P 与四格干预](../mechanism_20261222/factorial/README.md)、[合法换人](../mechanism_20261222/full_strength/README.md) | 保留为方法核心 | [五库树教师](../harbox_20261222/results/combined.csv)下 P 比完整蒸馏高 0.819 点。156 个可换格中 153 个原配训练响应更强，其中新人 F1 下降 86 格。恢复人员差异与改变归属是两个问题。 |
| [P2、按折投影 Fold、均分错类 C](../mechanism_20261222/projection/README.md) | 保留为受控实验工具 | 相对 Fold，P2 在六组中都较少破坏硬标签学生的正确判断。相对 C，仅 KU-HAR 树教师 F1 更好。四库树教师 C 比 LS10 低 0.026，恢复错类分配再低 0.207，合计低 0.233 点。沿这条替换顺序，额外错类关系最值得质疑。 |
| [动作来源](../mechanism_20261222/projection/relations/README.md)、[头与轨迹](../mechanism_20261222/projection/relations/paths/README.md)、[纠错与破坏](../mechanism_20261222/correction/README.md) | 保留关键对照与反例 | 只看教师在该动作的准确率，解释不了其他动作训练窗带来的迁移。轨迹与读出可分开检验。 |
| [J、O](../mechanism_20261222/projection/joint/README.md)、[M、MV、Cap](../mechanism_20261222/projection/postmix/retrain/README.md) | 保留数学边界，压缩性能分支 | J、O 说明哪些约束决定解。Cap 相对 P2 四库 −0.006 点，几何目标改善未变成稳定识别收益。 |
| [Select](../mechanism_20261222/projection/selective/README.md)、[Cross](../mechanism_20261222/projection/cross_update/README.md)、[Rel](../mechanism_20261222/projection/relations/README.md) | 停止作为候选算法迭代 | 四库相对 LS10 分别 −0.257、−0.151、−0.148 点。Rel 比同强度减量高 0.029 点，仅两库为正。 |
| Safe、Pair、Guard | 保留失败边界和应用案例 | 双学生保住部分纠错仍落后单投影，Guard 优于统一减量但未确立相对普通分数调整的优势。16 折中 10 折内层可追回的原错正例至多 2 条，包含重复种子。 |

上表的原 P 和 P2 还改变了训练损失等条件，不能串联为单因素累计收益。深度教师复用部分人员。各个符号代表对照或分支，不用把它们串成一个部署模型。

## 四　外部资料与复算

外部训练归原审查者，本地从已保存的分数复算。未执行压缩包内代码。以前的 [cae01d3](../review_cae01d3/README.md)、[48511f8](../review_48511f8/README.md)、[7d3a564](../review_7d3a564/README.md) 复核沿用原目录。7d3a564 的两份下载中表格与说明一致，没有重复导入。

[MotionSense 外部 CPU 逐人表](motion_cpu.csv.gz)保留 24 人、六种子的 13 个条件，共 1,872 行。从下列三包原始分数核对 10,709 窗的人员、折及真动作顺序后计分。前两包相同的 LS10 和 P2 只留一次。第三包使用单独的 L 基线。不可与本地 GPU 成绩跨表相减。

| 用户提供的文件 | 选择的内容及判断 |
|---|---|
| HAR_Audit_7946b2a.zip | Maximin 对 P2 的宏 F1 差 +0.121，同库[本地 M 重训](../mechanism_20261222/projection/postmix/retrain/README.md)为 −0.054。 |
| HAR_Evidence_a4d2897.zip | 原配 P2 低于三套整行错配均值 0.265 点。交叉矩投影 Projected 比等量缩放 Scale 低 0.011 点，NLL 更低。 |
| HAR_Replication_7f41489.zip | LS10 轨迹上重放 P2 头，L_P 相对 L 的宏 F1 −0.033，NLL −0.00459。L_X0 至 L_X2 保留坐站错配对照。[原路径复核](../review_7f41489/README.md)另存。 |
| Guard_Audit_9e5f09d.zip | [328 个数值](controls.npz)来自 models.npz 与 follow_inner.csv，仅含 Edges 原系数、Bias 和缩放步长。用本地内层分数重建强度及凸下界，外测验证计分。 |

[外部整数规划结果](external_bounds.csv)摘自最后一包 finalbounds.csv。按库内折求和再库间平均，允许 0.00004 分数容差及事后使用真值，固定两头、同折共用系数时，最多纠错占全部窗的数值范围约 0.2416% 至 0.2428%。纠错目标有一折求解状态未完成，净准确率目标有五折未完成。本地仅核对汇总和上下界次序，没有重跑整数规划。该上界不限制一般分类头或 CNN。

在仓库根目录只需后两行即可复算本地结果。第一行可选，从原包刷新精简输入及 CPU 表，需保留上列四个文件的原名。

~~~powershell
& .\.venv\Scripts\python.exe -B studies/kd_joint_20261220/review_9e5f09d/sources.py "$HOME/Downloads"
$env:OPENBLAS_NUM_THREADS = "1"
& .\.venv\Scripts\python.exe -B studies/kd_joint_20261220/review_9e5f09d/audit.py
~~~
