# 复算、训练与材料位置

[报告](README.md) · [ExtraSensory](extra.md) · [USC-HAD](usc/README.md) · [短动作与随机取窗](sampling/README.md)

## 本机环境

在本目录运行。原始传感器、人员标识、时间、位置与提取出的特征放在期刊工作树之外。分析目录含参与者编码、类别、平台以及逐窗预测，作为研究材料保管。原始资料与实验记录的分发遵循各自来源说明。分析不改动历史表或原始数据。已存在的关键来源和选择清单须与再次产生的结果一致。训练脚本会重写同名预测，计分会重写汇总表，比较两版结果时先在副本里运行。

本次使用 Windows、Python 3.11.7、NumPy 1.26.4、SciPy 1.11.4、pandas 2.3.1、scikit-learn 1.2.2、Matplotlib 3.8.0，另用 requests 和 threadpoolctl，FiHi 两表读取使用 PyArrow 14.0.2。图字体用 Microsoft YaHei。训练全部在 CPU 上，单森林单线程，按折和种子并行。调低进程数不改变任务清单。勿加 Python 优化选项，分折和对应关系的断言需要生效。

```powershell
Set-Location -LiteralPath 'D:\Work\毕业论文\期刊工作区\journal-confirmation-20261203\studies\imu_next\generalization_20261212'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = 'D:\anaconda\python.exe'
```

## 只核对已保存的预测

以下命令无需私有特征、下载和重新训练。保留相邻研究目录的代码和开发录制清单。第一条从预测独立重算 80 组分数，核对每次训练的窗口数和来源数。第二条从内层折外预测复核四轮重分折的 40 个决定。其余命令核对逐窗票数、标签命中、九窗实验中的来源数、轮换波动与各人窗数配平。

```powershell
& $py -X utf8 -B validate.py --predictions-only
& $py -X utf8 -B resplits/verify.py
& $py -X utf8 -B sampling/summary.py
& $py -X utf8 -B errors/audit.py
& $py -X utf8 -B breadth/report.py
& $py -X utf8 -B breadth/sensitivity.py
& $py -X utf8 -B balance/report.py
& $py -X utf8 -B phone_balance/weights.py
& $py -X utf8 -B phone_balance/report.py
```

[80 组复算](verified_metrics.csv) · [逐折配对](verified_budgets.csv) · [分折复算](resplits/verified.csv) · [抽样分布](sampling/coverage.csv) · [逐人删除的复算](balance/deletion.csv)

本机复核时用 Python 审计钩子拦截对本机数据目录的文件打开请求和网络连接。这九条命令分别在独立进程中运行通过。它们会重建统计表，不能单凭预测核实原始传感器到特征的转换。

后补的人员替换检查可另用 `& $py -X utf8 -B balance/deletion.py` 从原始预测和替换预测重算 22 位参与者的删除结果。 同一批训练者下的随机取样对照用 `& $py -X utf8 -B balance/random_report.py` 复算。 已知人的目标配对见 `& $py -X utf8 -B history/roles.py`。

其余由已保存预测直接重算的项目如下。第一批首项工作沿用官方五折，按折内人员配对重抽 2,000 次。后续独立采集按人整组重抽。输出中 change 为左减右，lo、hi 为单项百分位范围，family_lo、family_hi 为同一组预定差值的同时范围。留空表示这一项没有纳入该组。所有拟合保持固定。

```powershell
& $py -X utf8 -B score.py
& $py -X utf8 -B first_window.py score
& $py -X utf8 -B usc/score_usc.py
& $py -X utf8 -B usc/score_leakage.py
& $py -X utf8 -B followup/results.py all
& $py -X utf8 -B bridge.py
& $py -X utf8 -B resplits/summarize.py
& $py -X utf8 -B capacity/summary.py
& $py -X utf8 -B figures.py
```

## 本机已有的输入

- [ExtraSensory](https://extrasensory.ucsd.edu/) 依赖原有的 [接入缓存及旧研究](../partial_choice_20261212/reproduce.md)。在 `D:\Work\毕业论文\data\ExtraSensory_intake` 下保留发布摘要、原始标签、平台与官方分折、压缩包成员目录、早期候选清单及 1,036 段旧信号。保留 `partial_choice_20261212` 中开发、旧留出、补充取样、扩窗、前瞻与恢复组清单。回顾分析用旧研究的 predictions，容量诊断还用其 width/predictions 下 random_4101 至 random_4140。新取样和特征缓存写入同一接入目录下的 `generalization_20261212`。
- [USC-HAD](https://sipi.usc.edu/had/) 的压缩包放在 `D:\Work\毕业论文\data\USC-HAD.zip`。脚本从压缩包直接读 840 个文件。先检查内部字段、试次顺序和跨文件的相同点，再保存特征。
- [UTD-MHAD](https://personal.utdallas.edu/~kehtar/UTD-MHAD.html) 的官方 `Inertial.zip` 位于 `D:\Work\毕业论文\data\UTD_MHAD_cache`。使用原包 861 个 MAT，示例包不进入训练。只用六轴惯性测量，未使用视频或骨架。
- [FiHi v2](https://zenodo.org/records/15347282) 在本机数据目录下另存于 `FiHi_v2`。高频声谱与惯性测量的取数、训练和折外选择见[单独命令](fihi/reproduce.md)。

## 从来源清单重训

这是生成当前结果的依赖顺序。两条 fetch 命令只在本地缺少对应文件时需要访问原数据源。保留全部质检失败记录，不补抽。新增分析中没有重用测试数据训练新模型。

手机配平的逐次分配已保存在 [plan.npz](phone_balance/plan.npz)。每个下标先对应 [archive.csv](archive.csv) 的 932 段，再接旧研究 [records.csv](../partial_choice_20261212/records.csv) 中按原顺序筛出的 582 段开发录制，拼接后从 0 连续编号。重训原试验直接用已存分配。只在单独复查分配算法时运行下方注释掉的命令。SciPy 的混合整数规划求解器 HiGHS 可能在不同版本选中同样最优的其他组合，原分配和配套预测应成套保留。

```powershell
& $py -X utf8 -B retrospective.py
& $py -X utf8 -B intake.py select
& $py -X utf8 -B intake.py archive --jobs 6
& $py -X utf8 -B intake.py fetch --jobs 5
& $py -X utf8 -B intake.py fresh --jobs 6
& $py -X utf8 -B verify_sources.py
& $py -X utf8 -B develop.py --jobs 7
& $py -X utf8 -B predict.py --jobs 7
& $py -X utf8 -B score.py
& $py -X utf8 -B first_window.py all --jobs 5

& $py -X utf8 -B usc/prepare_usc.py
& $py -X utf8 -B usc/train.py all --jobs 5
& $py -X utf8 -B usc/score_usc.py
& $py -X utf8 -B usc/leakage.py --jobs 3
& $py -X utf8 -B usc/score_leakage.py
& $py -X utf8 -B selection.py

& $py -X utf8 -B followup/sample.py select
& $py -X utf8 -B followup/sample.py fetch --jobs 5
& $py -X utf8 -B followup/sample.py extract --jobs 6
& $py -X utf8 -B followup/compare.py --jobs 5
& $py -X utf8 -B followup/forests.py first --jobs 6
& $py -X utf8 -B followup/forests.py usc --jobs 6
& $py -X utf8 -B followup/forests.py second --jobs 6
& $py -X utf8 -B followup/results.py all
& $py -X utf8 -B bridge.py

& $py -X utf8 -B resplits/refit.py --jobs 8
& $py -X utf8 -B resplits/summarize.py
& $py -X utf8 -B resplits/verify.py
& $py -X utf8 -B capacity/capacity_fit.py --jobs 8
& $py -X utf8 -B capacity/summary.py
& $py -X utf8 -B sampling/events.py
& $py -X utf8 -B sampling/refit.py all --jobs 8
& $py -X utf8 -B sampling/summary.py
& $py -X utf8 -B errors/audit.py --sources
& $py -X utf8 -B errors/remaining.py
& $py -X utf8 -B breadth/fit_breadth.py all --jobs 8
& $py -X utf8 -B breadth/report.py
& $py -X utf8 -B breadth/sensitivity.py
& $py -X utf8 -B balance/train_balance.py all --jobs 8
& $py -X utf8 -B balance/refit_deletion.py --jobs 7
& $py -X utf8 -B balance/random_fit.py --jobs 7
& $py -X utf8 -B balance/random_report.py
& $py -X utf8 -B balance/deletion.py
& $py -X utf8 -B history/refit_roles.py --jobs 7
& $py -X utf8 -B history/roles.py
& $py -X utf8 -B balance/report.py
# & $py -X utf8 -B phone_balance/design_phone.py
& $py -X utf8 -B phone_balance/weights.py
& $py -X utf8 -B phone_balance/fit_phone.py --jobs 8
& $py -X utf8 -B phone_balance/fit_phone.py --uniform --jobs 8
& $py -X utf8 -B phone_balance/report.py
& $py -X utf8 -B validate.py
& $py -X utf8 -B figures.py
```

2026-12-13 的[方向复审](direction_review.md)收窄了外验。FiHi 仅执行[声音来源与外层选型](fihi/README.md)，包括[独立复算和绘图](fihi/reproduce.md)。三库人员互换暂停。两个惯性库在暂停前以 `exchange/fit_pairs.py inertial --jobs 7` 生成的预测保留，未执行人员互换的 FiHi 部分和三库联合计分。

## 对应哪些文件

| 要查的环节 | 先看 |
|---|---|
| 两批取样、历史排除、每折类别支持 | [第一批](flow.csv)、[来源交集](source_check.csv)、[训练支持](outer_support.csv)、[第二批](followup/flow.csv) |
| 候选、种子与选型 | [模型](models.py)、[内层分数](inner_scores.csv)、[选择](selected.csv)、[重复选择比例](inner_reselection.csv) |
| 完整预测与区间 | [第一批](pred_unseen.npz)、[第二批](followup/repeat.npz)、[前向](pred_forward.npz)、[配对计分](paired.py) |
| 改划分和改容量 | [不同折](resplits/effects.csv)、[打乱整段标签](capacity/effects.csv) |
| 其他采集、随机基准、完整录制 | [USC-HAD](usc/main_unseen_effects.csv)、[短动作清单](sampling/events.csv)、[比较](sampling/effects.csv) |
| 类别支持、错误和留人分配 | [原始标签核对](errors/rule_hits.csv)、[错误分层](errors/bands.csv)、[训练来源](breadth/coverage.csv)、[分数核对](breadth/checked.csv) |
| 控制各人训练窗数 | [配平方案](balance/protocol.md)、[各折核对](balance/audit.csv)、[重抽差值](balance/effects.csv)、[逐人删除](balance/deletion.csv)、[随机取样对照](balance/random_effects.csv) |
| 手机的人员与类别配平 | [分配和整数规划](phone_balance/design_phone.py)、[实际权重](phone_balance/weight_shift.csv)、[配对效应](phone_balance/effects.csv)、[等权复核](phone_balance/uniform_effects.csv) |
| 已训练过的人的不同动作 | [人和动作的配对](history/README.md)、[同一条录制上的反例](history/records.csv)、[互换同一名额，已暂停](exchange/protocol.md) |

同一批内用 record 对齐预测。不同数据集与不同取样批次的编号会重用，跨批定位要附带库名和批名。窗口数组的最后一维通常为首、中、尾三个位置。短动作和随机取窗的 *_pred.npz 额外保留每个类别获票数，顺序为方案、种子、录制、位置、类别。每窗 128 票，三窗相加为 384 票。
