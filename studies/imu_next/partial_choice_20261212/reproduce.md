# 复算路径与数据结构

这一批新录制仍来自 ExtraSensory。与旧队列的交集见 [historical_support.csv](historical_support.csv)。旧表的 person 有些是从零起的稠密编码，不能直接与当前编号求交。脚本从旧窗口清单恢复源记录，再核对旧实验的测试顺序和覆盖。

## 当前主稿的复算入口

第 3.1–3.4 节先看[叶 5 配对方案与复算](../mean_recovery/paired/README.md)，再按[扩窗训练和独立核验](../mean_recovery/width/README.md)执行。只复算已有预测可跳过 fit_width.py。第 3.5 节对应[扩充池](../mean_recovery/README.md)，第 3.6 节选择与外层复算见[逐折选择](../mean_recovery/paired/choose.py)与[外层评分](../mean_recovery/paired/outer_result.py)。下文的原手机验证端实验现在归入 S16。

## 从哪一步开始

- 看结论先读 [README](README.md) 和[主分析约定](protocol.md)，再看[训练支持补充](support_protocol.md)、[置换检查](permutation_protocol.md)。其余解释性实验分别有[线性模型](linear_protocol.md)、[改变其他人的训练尺度](scale_protocol.md)和[训练窗口投票](vote_protocol.md)的说明。 [替换训练中的竞争声音](competition_protocol.md)与[等总帧数分配](allocation_protocol.md)只用开发集。
- 已有预测时，从下方“只读预测复算”开始即可。保留主预测与汇总，不需要联网和原始私有特征就能重算宏 F1、选择规则与重抽结果。部分命令会在当前目录重写同名分析表，建议复算时使用副本。复用相同工作树的数据缓存可以从训练开始。
- 运行平台为 Windows，Python 3.11.7，NumPy 1.26.4，pandas 2.3.1，SciPy 1.11.4，scikit-learn 1.2.2。复验小差异时先核对库版本。树模型每个实例用一个线程，跨实例并行。CPU 线程池数可调，不涉及 GPU。训练时勿使用 python -O，流程中的分组和逐值核对依赖断言。
- 所有命令从当前实验目录启动。原始测量、设备 UUID、位置与时间只保存在本地数据缓存。下文的变量指向已有 ExtraSensory 接入目录。受试编号为源文件排序号。研究表仍含个体层的类别和设备信息，只作本地研究材料。

## 原始记录和特征

现有缓存根目录包括 original_labels.zip、features.zip、locations.zip、partition.zip、audio.directory、raw_acc.directory、selected.csv、attoumi_sample.csv、两本原作者 notebook。追溯旧队列还需 attoumi_raw 和旧 Git 对象。此前的接入说明见[数据接入](../../imu_intake_audit/extrasensory/)及[15 类分类](../classifier/)。本轮只向缓存中的 partial_choice_20261212 子目录写入新资料。fetch 从 UCSD 分段读所选 ZIP 成员，已存在同长度文件时复用。缺失或损坏时停止，原始全录制均值须和独立发布摘要吻合。

```powershell
$cache = 'D:\Work\毕业论文\data\ExtraSensory_intake'
python -X utf8 -B cohort.py $cache select
python -X utf8 -B context_audit.py $cache
python -X utf8 -B cohort.py $cache fetch --jobs 5
python -X utf8 -B prepare.py $cache --jobs 6
python -X utf8 -B cohort_audit.py $cache
python -X utf8 -B balance.py
```

候选记录的 record 是 candidates.csv 的零基行号。质检先排除不合格信号，再剔除合格段数不足四的整组。记录清单按人、类别和组内录制时间排序。组内 rank 为 0、1、2 的三段进入开发集。各自过滤 records.csv 并重置索引后，行号才等于 dev.npz 或 locked.npz 中的位置。后两者不在研究目录。

## 训练与固定选择

```powershell
python -X utf8 -B fit.py $cache inner --jobs 7
python -X utf8 -B fit.py $cache inner --jobs 7 --balanced
python -X utf8 -B select_model.py $cache
python -X utf8 -B select_model.py $cache --balanced
python -X utf8 -B linear.py $cache inner
python -X utf8 -B fit.py $cache outer --jobs 7
python -X utf8 -B fit.py $cache outer --jobs 7 --balanced
python -X utf8 -B linear.py $cache outer
```

在训练中断且输入及代码完全未变时，fit.py 可加 --resume 复用已完成面板。不要把其他试验的预测复制过来。outer 入口先从本套开发预测重算所有候选选择，并与已存表对照。不同方法在同一面板只拟合一次终训集合，同选者直接共用逐窗输出。平衡分折与官方分折完全相同的已知人角色和终训只算一次。D 使用分折，因此即使在已知人情形也随分折重新验证。

## 只读预测复算

下面的 $cache 仅为各命令统一接口，在本段不需要读取其内容。按人重抽先重算每名候选的加权 F1，再重选。不是把正确率直接按参与者取平均。每次按人删除也重做选择，模型本身保持固定。统计单位仍是参与者。

```powershell
python -X utf8 -B select_model.py $cache
python -X utf8 -B select_model.py $cache --balanced
python -X utf8 -B bootstrap.py $cache
python -X utf8 -B bootstrap.py $cache --balanced
python -X utf8 -B mechanism.py $cache
python -X utf8 -B refit_sensitivity.py $cache
python -X utf8 -B refit_sensitivity.py $cache --balanced
python -X utf8 -B outer.py $cache
python -X utf8 -B outer.py $cache --balanced
python -X utf8 -B stability.py $cache
python -X utf8 -B stability.py $cache --balanced
python -X utf8 -B joint_seeds.py $cache
python -X utf8 -B class_influence.py
python -X utf8 -B class_influence.py --balanced
python -X utf8 -B verify_weights.py $cache
python -X utf8 -B verify_weights.py $cache --balanced
```

seed_budget 用 40 个选型种子生成 2,000 套随机次序，种子为 314159。每套取相同的前 5、10、20、30 个种子，所有候选和折共同使用。1 个种子时直接枚举 40 种，40 个时只有一种。终训分数始终用独立的 40 个种子。该表作为补充解释，量出种子预算对选择影响的大小。同一个人的数据和同一批模型被重复使用，不能据此报告上千个独立重复的标准误。

## 复训核查与解释性分析

```powershell
python -X utf8 -B verify_replay.py $cache inner
python -X utf8 -B verify_replay.py $cache inner --balanced
python -X utf8 -B verify_replay.py $cache outer
python -X utf8 -B verify_replay.py $cache outer --balanced
python -X utf8 -B permutation.py $cache --jobs 1
python -X utf8 -B probability.py $cache --jobs 1
python -X utf8 -B scale.py $cache
python -X utf8 -B vote_sources.py $cache
python -X utf8 -B competition.py $cache
python -X utf8 -B retrieval.py $cache
python -X utf8 -B verify_competition.py $cache
python -X utf8 -B allocation.py $cache
python -X utf8 -B single_sensor.py $cache
python -X utf8 -B within_person.py $cache
python -X utf8 -B verification/verify_allocation.py $cache
python -X utf8 -B crossed.py $cache --jobs 5
python -X utf8 -B verification/verify_crossed.py $cache
python -X utf8 -B verification/crossed_f1.py
python -X utf8 -B figures.py $cache
```

competition.py、allocation.py、single_sensor.py、within_person.py 加 --replay 时读取已存预测，跳过拟合。来自 float32 压缩的概率重算时末位可有微小出入。只复查乱序标签可用 single_sensor.py 的 --check。figures.py 需要已生成置换、概率分解和两套外层表，使用 Matplotlib 静态输出。旧 50 人选型复核从 [legacy](legacy/README.md) 单独运行。

## 特征表查重、独立录制与训练标签检验

按以下顺序运行。极值审计不会改变主实验分类器。UCI 命令在缓存上一层找 UCI-HAR.zip。另批 720 段 MFCC 和 484 段双传感器候选需访问 UCSD，已下载的成员可复用。新抽录制清单在本机缓存中。复核训练记录时要区分主样本 record 和 transfer 的独立零基行号。

```powershell
python -X utf8 -B screening.py $cache
python -X utf8 -B extrema.py $cache
python -X utf8 -B extrema.py $cache --unique
python -X utf8 -B extrema_curve.py $cache
python -X utf8 -B extrema_false.py $cache
python -X utf8 -B extrema_uci.py $cache
python -X utf8 -B extrema_history/verify_extrema.py $cache
python -X utf8 -B prospective/sample.py $cache select
python -X utf8 -B prospective/sample.py $cache fetch
python -X utf8 -B prospective/evaluate.py $cache
python -X utf8 -B evidence_figures.py
python -X utf8 -B transfer/sample.py $cache select
python -X utf8 -B transfer/sample.py $cache fetch --jobs 4
python -X utf8 -B transfer/sample.py $cache extract --jobs 5
python -X utf8 -B transfer/train.py $cache regular --jobs 4
python -X utf8 -B transfer/train.py $cache history --jobs 6
python -X utf8 -B transfer/evaluate.py regular
python -X utf8 -B transfer/evaluate.py history
python -X utf8 -B transfer/history_influence.py
python -X utf8 -B transfer/verify.py $cache
python -X utf8 -B transfer/bridge.py $cache
python -X utf8 -B transfer/context_train.py $cache --jobs 3
python -X utf8 -B transfer/context_scores.py fixed
python -X utf8 -B transfer/context_scores.py history
python -X utf8 -B transfer/verify_context.py $cache
python -X utf8 -B transfer/sources.py $cache --jobs 4
python -X utf8 -B transfer/source_scores.py
python -X utf8 -B transfer/transition.py
python -X utf8 -B transfer/verify_sources.py $cache
python -X utf8 -B transfer/case_review.py $cache
python -X utf8 -B transfer/label_check.py $cache
python -X utf8 -B transfer/no50.py $cache --jobs 4
python -X utf8 -B transfer/exclude_case.py $cache --jobs 4
python -X utf8 -B transfer_figures.py
```

已有存档时，transfer 下只需按顺序执行 evaluate 的两条命令、bridge（加 --replay）、context_scores 的两条命令、source_scores 和 transition。除 bridge 保留一个未读取的缓存占位参数，这些计分脚本都不用缓存。train 的 history 阶段和 sources 可在相同数据、脚本和环境下用 --resume 续算，按人保存。重新拟合的脚本不能代替独立验证。每次训练用到的内容见[同人历史约定](transfer/protocol.md)、[四格替换](transfer/source_protocol.md)、[情境置换](transfer/context_protocol.md)及[同一模型跨批](transfer/bridge_protocol.md)。

[近邻筛查](screening.md) · [极值检索与自己的 CSV 用法](extrema.md) · [旧 55 人](extrema_history/README.md) · [另批 666 段](prospective/README.md) · [训练历史和本人未见组合](transfer/README.md) · [UCI HAR 独立拟合及留链复验命令](uci_control/README.md)

原始标签核对读取公开的规则映射和标注表。50 号设备的敏感性是事后检查，分别使用 no50.py --score-only 和 exclude_case.py $cache --replay 复算已有预测。两者均不用原始信号重新拟合。history_influence.py 仅依赖已有经历汇总表。

## 延长音频上下文

先生成[三档音频特征](width/extraction.md)。复用原 84 帧自然内层表及跨批对照中的记录顺序。168 和 257 帧全部重训。外层入口先核对选择，六个面板每次分别存档，train_width.py 可在内容和参数不变时加 --resume。已有逐窗结果可只运行 choose_width.py 和 evaluate_width.py。

```powershell
python -X utf8 -B width/prepare_width.py $cache
python -X utf8 -B width/train_width.py $cache inner --jobs 8
python -X utf8 -B width/choose_width.py
python -X utf8 -B width/check_scores.py
python -X utf8 -B width/screen_width.py $cache inner
python -X utf8 -B width/check_hits.py $cache
python -X utf8 -B width/verify_width.py $cache inner
python -X utf8 -B width/train_width.py $cache outer --jobs 8
python -X utf8 -B width/evaluate_width.py
python -X utf8 -B width/verify_width.py $cache outer
python -X utf8 -B width/screen_width.py $cache outer
python -X utf8 -B width/check_outer.py
python -X utf8 -B width_figures.py
```

width/predictions/inner_f.npz 依次为长度、方向、处理、开发种子、同段或另段、录制、首尾。outer_f.npz 依次为长度、处理、终训种子、录制、三窗。后者拼原批与新增批，先取 512 段，再接开发内人员的 412 段，由 idx 对应该合并清单中的位置。record 只在各自批次内唯一。

[扩窗结果](width/README.md)中，screen_width.py 的 inner 步骤读取训练及验证摘要并固定筛查结果，outer 步骤用已存终训预测复算这些选择的自然测试分数。check_scores.py 和 check_outer.py 分别独立核对内、外层点估计。verify_width.py 从特征另行抽样复训。

### 同一录制提供多个训练窗

以下依次为[多窗诊断](width/repeated.md)、[另批随机划分](width/split_protocol.md)和[等训练量的三折分类](width/random_protocol.md)。第三、四条命令使用 prospective 的原始音频与 quality.csv，前文的 prospective/evaluate.py 会产生该表。没有网络请求和外层再选择。用现有预测复算三折成绩和绘图可直接执行最后三条。

```powershell
python -X utf8 -B width/repeated.py $cache
python -X utf8 -B width/verify_repeated.py $cache
python -X utf8 -B width/split_audio.py $cache
python -X utf8 -B width/split_errors.py $cache
python -X utf8 -B width/random_train.py $cache --jobs 9 --resume
python -X utf8 -B width/verify_random.py $cache
python -X utf8 -B width/random_scores.py
python -X utf8 -B width/random_support.py
python -X utf8 -B random_figures.py
```

width/predictions/random_s.npz 用 4101–4140 区分划分，pred 依次为两种划分、三个长度、两个配对森林种子、三套处理、1,746 个原序窗。folds 为每窗被用于验证的折号。flag 只对应按窗分折，按长度、原序窗和五种查验规则存储。train_f1 的末轴是折。原序与 records.csv 中 dev 的三窗顺序一致。两套随机数的比较只作稳定性核查，任何一次划分都不增加参与者数。

要核查自己的 52 列摘要，用 [audit_pairs.py](width/audit_pairs.py) 及[示例](width/repeated.md)。建议用两个数据分区的完整表，反向过滤的命中会随查验表组成改变。

### 从没有来源编号的特征表恢复分组

开发、原留出、补充和前一批 666 段分别建表。已有本地数据可按下面的顺序复核。新抽的 594 段候选由 select 命令写到本机 group_holdout，fetch 只读取所选公开 MFCC 的压缩成员，已下载且长度匹配时复用。已有 extract.npz 时可省略三条 new_audio 命令，verify_new_audio.py 仍需新批的成员清单和 MFCC 原文件。group_limits.py existing 还需旧的 attoumi_raw。后抽音频没有活动分类预测。

```powershell
python -X utf8 -B width/group_eval.py $cache existing
python -X utf8 -B width/group_replay.py $cache
python -X utf8 -B width/group_limits.py $cache existing
python -X utf8 -B width/new_audio.py $cache select
python -X utf8 -B width/new_audio.py $cache fetch
python -X utf8 -B width/new_audio.py $cache extract
python -X utf8 -B width/group_eval.py $cache holdout
python -X utf8 -B width/group_limits.py $cache holdout
python -X utf8 -B width/group_people.py $cache
python -X utf8 -B width/verify_new_audio.py $cache
python -X utf8 -B width/verify_groups.py $cache
```

[恢复规则与使用示例](width/groups.md)仅依赖查重特征。group_rows.py 独立运行时需同目录的 audit_pairs.py。分组后的数值编号只用于分折，不用作预测特征。

## 查表

| 文件 | 行或数组含义 |
|---|---|
| records.csv、roles.csv、split_audit.csv | 录制级索引，六次分工，以及每个面板的训练与外层支持。-1 用全体开发人，0–4 表示被完整留出的那一折。 |
| predictions/roles_f.npz | pred 的轴依次是方向、模型、处理、种子、验证条件、面板内记录、端点。idx 指向开发清单。每个方向三个循环合在一起，A、B 的目标最终按相同录制顺序排列。 |
| predictions/subject_f_g.npz | 训练排除 f 和 g 两折，测试这两折的开发首尾。对 f 的选择只取 g 的结果，反向同理。只有一个编号时用于已知人场景的按人验证。 |
| predictions/outer_f.npz | 模型、处理、终训种子、外层段、自然窗。idx 指向外层清单。已知人和留人对同样的 512 段评分。 |
| choices.csv、inner_scores.csv | 选型表和各项均分、两半种子、两种方向与两端点分别计分的结果。单独看方向时，固定 C 应配 A 正向与 B 逆向。endpoints.csv 已这样对齐。 |
| inner_training.csv、outer_training.csv | role_fit 是 A/B 模型的训练成绩，B0 是相同模型的另段验证。subject_validation 另训了按人模型。outer_training 是全部开发窗重训后的拟合分，不能与另一套模型的验证分直接相减。 |
| gap_changes.csv | 主比较取 trees128、native 相对 common_g、h=83 下的 A 和 excess，同时范围只覆盖这两项。accuracy_changes.csv 的逐人逐类差来自正确率，两者口径不同。 |
| resampling.npz、outer_by_seed.npz | resampling 的第零次为原数据，1–2000 为同权重按人重抽，后面按 person 升序逐人删一。selected 编号为模型编号乘 3 加处理编号。outer_by_seed 的 scores 为已知或留人、策略、种子，resampled 为评估情形、固定或重选、抽取、策略。 |
| outer_scores.csv、outer_contrasts.csv | 分数为百分制，差值为 a 减 b 的百分点。正负和零次数按重选结果计。same_all 要求所有外层面板都同选。重复出现相同选择时差值为零。 |
| outer_subsets.csv、training_support_f1.csv | 子集使用全体锁定方案，未在子集上调参。固定 15 类与子集中有真值的类别均分并列。另列官方各折训练均有支持的 14 类均分，保留所有测试误报。 |
| refit_sensitivity.csv | 把一折人从评分对象中删去，与把同一折人从训练和评分两处都删去相比较。restricted 与 refitted 的目标相同，后者重新拟合。 |
| seed_budget.csv、seed_budget_differences.csv | 用不同种子数重选，对全部独立终训种子计分。all_panels_match 要求已知人的一次选择或留人的五次选择都复现。 |
| task_metrics.csv、resampling_support.csv | 训练多数类、按人等权、录制投票及各时间窗。重抽分完整支持和缺类两个子集，仅变化评估权重。 |
| permutation_scores.csv、permutation_changes.csv | 按录制乱序的分数与配对变化。原预测在 predictions/permuted.npz，另有单传感器和独立核验表。 |
| diagnostics/within_summary.csv、within_seeds.csv | 人与首轮角色内置换，multi 只计有多类的 42 人，all 是全体，changed 只计新标签与真值不同的目标。 |
| diagnostics/single_sensor.csv、retrieval.csv | 前者以单路或双路无纬度输入拟合，后者只用训练音频的最近距离，未用活动标签作为特征。 |
| joint_seeds.csv | 官方主森林按人、另按两套种子或两者同时重抽的选型后果。只重抽人的选择和全部得分必须与主分析一致。 |
| diagnostics/source_weights.npz、vote_*.csv | 聚合后的逐录制来源权重按种子、处理、录制、声音条件、字段排列。checked 是实际逐窗核验次数。 |
| diagnostics/competitor_predictions.npz | 硬预测依次是背景动作方向、近远、处理、种子、重合量、录制、端点。来源权重按种子、近远、处理、录制、重合量、字段排列。 |
| diagnostics/allocation_predictions.npz | 硬预测依次是树数、有无训练中窗、处理、轮换、种子、0 或 83、组、组内成员、首尾。ids 指开发集的行号。 |
| class_influence.csv、class_person_hits.csv | 每个类对实测 L 的贡献与每名受测人的真阳性均数。remaining 保留原混淆矩阵，只平均另外 14 类。 |
| diagnostics/crossed_*.npz | pred 依次为方向、种子、两种尺度、动作与声音的四格、共用帧档、开发段、首尾。sources 已按方向、种子和首尾平均，保留处理、四格、档、段、来源分量。 |
| diagnostics/extrema_*.csv | 每个训练库中的最高票和过线数量、同向极值、定位正确与误报。unique 表示不计重复的训练列值。 |
| transfer/regular.npz、transfer/history/ | 固定方案的全体与官方留人逐窗预测，以及各受测人有无本人训练资料的配对拟合。每人文件含逐种子供体替换清单。 |
| transfer/bridge.npz、bridge_classes.csv | 同一批模型对原 512 段的新预测。分批、分组加权的每个类别贡献为该项 F1 差除以 15。 |
| transfer/context.npz、context_effects.csv | 只在同一人、同一主动作内部重排标签。first 真实训练，second 组内重排。history_context_effects 则为 first 换入本人记录，second 完全排除本人。 |
| transfer/hybrid/、source_effects.csv | 01 换本人声音，10 换本人动作与纬度。00 和 11 取自 history。对每个目标，三窗、40 种子、供体清单和两种处理一一配对。 |
| transfer/source_transitions.csv、source_resample.csv | 判对、误判为本人已有类别、误判为其他类的三向转移。逐人删除和人、种子分别或同时重抽。 |
| width/random_by_split.csv、random_summary.csv | 40 次随机三折分窗与整段划分的逐次结果及平均数。same_group 是与相应整段分组完整计分同选，agree 是同一划分两个森林各自同选。|
| width/random_components.csv | 自动筛查与按段重训的差距，顺着筛查漏误、同批窗更换训练方式、整段重训改变计分清单的顺序逐项相减。mae 是逐次差值绝对值的平均。|
| width/random_support.csv、random_known.csv、random_budget.csv | 看过三折结果后，检查固定 15 类的分母、在参与者可见条件相同的窗上重算，以及配对平均不同划分次数。见[训练和样本量](width/random.md)。 |
| balanced/、diagnostics/、legacy/ | 补充人群划分，线性与来源机制分析，旧 50 人重选复核。两次分折是相同样本。 |

模型顺序是 128 树、前 8 棵、128 树叶最小样本 5、128 树无纬度。处理顺序为原尺度、统一 g、RMS。条件依次是 A 的 0/36/52/83/84、B 的相同位置，最后可附 D。A 使用有中窗进训练的录制，B 的中窗在该轮未进训练。B83 的 83 指相对自身中窗的位置，和实际训练仍共享零帧。终训使用自然对齐三窗，不移植声音。

上段顺序只适用于原主实验。transfer 内用文件里保存的 branches 和 seeds 读取轴顺序，统一 g 在原尺度之前。UCI HAR 使用另一套 6 类任务，重训与混合窗位的命令见[独立流程](uci_control/mixed.md)。
