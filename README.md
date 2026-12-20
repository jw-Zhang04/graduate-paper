# 本科 #112 · 轻量视频活动识别中的知识蒸馏

本科论文以 RLVS 打斗／暴力短片识别为主实验，OWF 为冻结模型的跨来源检验，Hockey Fight 为补充对照。UCI HAR 保留作按人划分的前期基线。

## 从哪里开始

**[论文问题与主表](docs/本科112_研究贡献.md)**　轻量学生需要知道教师给每条视频的精确分数吗？12 个种子下，按类共享教师分数、每片增加一位高低档标记、恢复逐片精确分数的第 30 轮 macro-F1 分别为 76.23%、76.09%、76.16%。一位标记没有提高最终平均 F1。精确分数的排序略好，未校准的概率损失更高。[共享表与原均值规则的差别](experiments/video_kd_pilot/training_audit_20261212/ASSIGNMENT.md) · [按轮次、种子查看](experiments/video_kd_pilot/training_audit_20261212/training-report.html)

**[训练、过拟合与重新分组复核](experiments/video_kd_pilot/training_audit_20261212/README.md)**　逐片蒸馏通常让学生更好地区分正负短片的先后，默认分类的提升很小。全帧筛查发现 7 对连续重叠，5 对在原四折跨边界。保守合并后，KD 相对硬标签 CE 的 AUC 平均高 0.41 点，10/12 个种子、4/5 套划分和 16/20 个折同向。macro-F1 平均高 0.18 点，6/12 个种子同向。两种训练都有概率过拟合。[教师分数与学生训练](experiments/video_kd_pilot/training_audit_20261212/MECHANISMS.md) · [前期 UCI HAR 的按人复核](experiments/video_kd_pilot/training_audit_20261212/UCI.md)

### 旧三种子实验与 Pro 复核

**[12 月 12 日本地复核与互补蒸馏](experiments/video_kd_pilot/confidence_tiers/review_dec12/LOCAL_REVIEW.md)**　固定第 30 轮，精确 KD 比硬标签训练的开发 AUC 高 1.65 点，macro-F1 高 0.49 点，后者区间跨零。新增 24 个学生后，低档精确相对高档精确的 AUC 差为 +0.86 点，去掉折 2 后为 −0.27 点。[逐折图](experiments/video_kd_pilot/confidence_tiers/review_dec12/hybrid_scores/fold_seed.png) · [Pro 审阅与复算](experiments/video_kd_pilot/confidence_tiers/review_dec12/README.md)

给同一轻量学生依次保留真类、高低置信档、本片精确分数的对应，RLVS 开发 AUC 从 0.8543 升至 0.8647、0.8777。即使教师把一对暴力与非暴力片排反，精确配对学生也比全类交换学生更常把它们排对。这个结果在 RLVS 开发和内部留出同向，换到 OWF 和 Hockey 后方向改变。[本科论文的研究问题与贡献](docs/本科112_研究贡献.md) · [三种分配](experiments/video_kd_pilot/confidence_tiers/README.md) · [近三年文献与新实测](experiments/video_kd_pilot/confidence_tiers/transfer/README.md)

**[一图读懂论文](docs/本科112_一图读懂论文.md)** · [实验与证据索引](docs/112_实验进展.md) · [由硬标签学生给同档片排难度的消融](experiments/video_kd_pilot/confidence_tiers/student_order/README.md) · [RLVS 预训练教师实验](experiments/video_kd_pilot/pretrained_teacher/README.md) · [原视频教师的三库结果](experiments/video_kd_pilot/grouped_v2/thesis_results.csv)

## 视频与惯性传感器蒸馏

**[研究问题与两项贡献](studies/kd_joint_20261220/CONTRIBUTIONS.md)**　同类样本需要各自的教师分数吗？固定学生和训练预算，分开检验分数与样本的对应、需要保留的细节。再把学生输出变化逐一对到新增错误与纠正的旧错上。下面各阶段是回答这一问题的证据。

**[期刊延伸第三阶段独立验证](studies/kd_joint_20261220/phase3/README.md)**　REALDISP 17 人按人留出。树教师下 17 人的类内变化方向都更接近教师，宏 F1 平均低 0.76 点。深度教师下平均低 0.66 点。纠正旧错的收益被新增错误抵消。[主图](studies/kd_joint_20261220/phase3/realdisp.png) · [复现](studies/kd_joint_20261220/phase3/REPRODUCE.md)

**[第二阶段补充实验](studies/kd_joint_20261220/phase2/order/README.md)**　完整逐窗分数相对按类共享的宏 F1 两升两降。分别从真类置信度、其他类别相对分数开始恢复，检查两种信息的效果是否依赖起点。

**[期刊延伸第二阶段结果](studies/kd_joint_20261220/phase2/README.md)**　为什么学生更像教师却没认对更多动作？树教师下，两个库的模仿增量有 82% 和 69% 来自其他动作之间的分数变化。换深度教师后相似度优势很小。硬标签学生和部分深度教师出现后期过拟合，已分别按留人验证选轮。[结果与过拟合图](studies/kd_joint_20261220/phase2/mechanism.png)

**[期刊延伸第一阶段结果](studies/kd_joint_20261220/phase1/README.md)**　USC-HAD 与 MotionSense 的六种子实验中，保留本窗真类概率、按类别共享其他动作比例的学生在未见用户上平均宏 F1 最高。恢复完整概率后，预测更像教师，平均分类收益没有同步提高。[独立复审与修订计划](studies/kd_joint_20261220/REVIEW_PLAN.md) · [训练曲线和逐人变化](studies/kd_joint_20261220/phase1/paired.png)

**[两条蒸馏研究如何合并](studies/kd_joint_20261220/README.md)**　本科保留 RLVS 视频为主实验。四个惯性库补充检验多分类中教师怎样分配其他动作的概率。类别共享相对逐样本蒸馏的最终宏 F1 在视频上高 0.07 点，在四个惯性库平均高 1.40 点。两域分别报告。

[多传感器教师的优势能否传给单传感器学生](studies/har_distillation_20261220/README.md)　USC-HAD 更换教师输入的实验提供动机。原有多模态融合评价协议研究继续独立。

## 早期传感器研究与学习材料

| 用途 | 入口 |
| --- | --- |
| 在本机训练或复现实验 | [Windows HAR 环境与 CUDA 入口](docs/HAR环境.md) |
| 查看少标注时教师软概率能否超过硬伪标签 | [MotionSense 低标注验证](experiments/label_budget_kd/README.md) · [SelfHAR 精读](docs/少标注蒸馏_文献精读.md) |
| 判断怎样缓解过拟合、什么样的蒸馏差距值得追 | [原论文精读与本地配对实验](docs/提示词1_过拟合与蒸馏效应.md) |
| 检查增加 MotionSense 训练数据对两种手机场景的影响 | [五类联合训练与蒸馏对照](experiments/uci_motion_kd/README.md) |
| 查看前期 UCI 的测试成绩、逐人误差与 CPU 延迟 | [UCI HAR 正式结果](experiments/uci_kd_thesis/正式测试结果.md) · [训练与复现入口](experiments/uci_kd_thesis/README.md) |
| 查阅早期 1D CNN 研究方案 | [传感器研究框架](docs/本科论文研究框架_1D_CNN与知识蒸馏.md) |
| 阅读前期选题与学习笔记 | [早期选题记录](docs/选题决定与学习起点.md) |
| 比较选题及单人实施条件 | [研究方向总览](docs/HAR_研究方向总览.md) |
| 看动作切换时两种教师怎样影响学生 | [11 月 28 日独立核对与选题判断](docs/窗口标签与动作切换_独立核对.md) · [Pro 原报告](studies/har_policy_20261127/research/round6_policy/report/HAR_KD_independent_review_20261127.md) |
| 查看排期 | [毕业论文十二周进度计划](docs/毕业论文十二周进度计划.pdf) |
| 比较 UCI HAR 的补充训练数据 | [MotionSense 与 PAMAP2 英文会议简报](docs/MotionSense_and_PAMAP2_comparison.pdf) · [本地数据与下载来源](data/README.md) |
| 了解已有结果 | [11 月 26 日研究进展](studies/har_cnn_20261126/output/har_cnn_20261126/HAR_1D_CNN_研究进展_20261126.pdf) · [汇总数据](studies/har_cnn_20261126/output/har_cnn_20261126/analysis_summary.json) |
| 阅读 UCI HAR 训练代码 | [run_cnn.py](studies/har_cnn_20261126/research/round5/cnn_experiments/run_cnn.py) · [实验协议](studies/har_cnn_20261126/research/round5/cnn_experiments/protocol.md) |
| 阅读 MotionSense 训练代码 | [run_motionsense.py](studies/har_cnn_20261126/research/round5/motionsense_experiments/run_motionsense.py) |
| 查看依赖、数据准备与复现命令 | [11 月 26 日 UCI HAR 与 MotionSense](studies/har_cnn_20261126/README.md) · [11 月 27 日 OPPORTUNITY 训练与连续评价](studies/har_policy_20261127/research/round6_policy/README.md) |
| 开始新实验 | [experiments/](experiments/) |

## 目录约定

- `studies/` 按日期保留研究快照及其包内路径。11 月 26 日快照包含 UCI HAR、MotionSense 时序 CNN 实验。11 月 27 日快照包含 OPPORTUNITY 的训练代码、权重、逐窗预测、事件表，以及 HAPT 的标签审计。两个快照的模型指标均用于开发选题。
- `experiments/` 存放后续实验。每项实验的代码直接入库，输出写入该实验自己的目录，以便和历史结果比较。
- `docs/` 存放进度计划、前期报告与后续论文稿件。`examples/` 存放已有的独立练习脚本。
- `data/` 存放本机公开数据及其原始下载包。云端数据快照使用 GitHub Releases 附件单独存放；原始 ZIP 由 Git 忽略。下载入口、许可与放置路径见[数据说明](data/README.md)。
- `archives/` 存放原始交付 ZIP 的本机备份。日常查阅和复现使用 `studies/` 中展开的文件。

## 查看命令行入口

从复现目录运行，在已安装原始复现说明所列依赖的 Python 环境中执行：

```powershell
Set-Location .\studies\har_cnn_20261126
python research/round5/cnn_experiments/run_cnn.py --help
python research/round5/motionsense_experiments/run_motionsense.py --help
```

如需重训，在独立工作副本中按原始复现说明操作，以保留历史权重和结果。
