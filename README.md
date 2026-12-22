# 本科 #112 与期刊延伸 · 轻量人体活动识别中的知识蒸馏

## 轻量惯性活动识别

**[最新机制研究与审稿结论](studies/kd_joint_20261220/mechanism_20261222/README.md)** · [实验索引](studies/kd_joint_20261220/README.md) · [新来源复现](studies/kd_joint_20261220/independent_20261222/README.md) · [数据及复算范围](studies/kd_joint_20261220/mechanism_20261222/reproduce.md)

**[三库留人验证与训练机制](studies/kd_joint_20261220/selection/README.md)**　同一个三轴学生，分别在 MotionSense、WISDM 和 KU-HAR 上检验。仅凭训练人选择教师监督，能否比调好标签平滑多认对动作？[外部复算包的独立核对](studies/kd_joint_20261220/review_1785bd2/README.md) · [数据与复算入口](studies/kd_joint_20261220/selection/reproduce.md)

### MotionSense 的前两阶段

1. [基础模型与人员划分](studies/kd_joint_20261220/base_ce/compact/README.md)　充分使用训练人员录制，按人验证选步。
2. [第一阶段 · 教师信息与分类收益](studies/kd_joint_20261220/motion_kd/README.md)　完整蒸馏相对硬标签的宏 F1 差为等步数 −0.81 点、各自早停 −0.03 点。
3. [第二阶段 · 两名受试者的错误归因](studies/kd_joint_20261220/motion_kd/causes/README.md)　站立主导了模仿指标的下降，新增错误来自坐姿和动态动作。[逐动作图](studies/kd_joint_20261220/motion_kd/causes/actions.pdf)

## 视频研究与本科拟题

本科 #112 目前以 RLVS 打斗／暴力短片识别为主实验。OWF 和 Hockey Fight 保留原协议的跨来源与补充结果，UCI HAR 为按人划分的前期基线。

**[从本科到期刊的研究主线](studies/kd_joint_20261220/CONTRIBUTIONS.md)**　教师给每个样本的额外信息，有多少能转化为正确分类？视频先比较类别共享、分档和逐片分数。多分类惯性识别进一步固定真类概率，检验教师如何分配剩余概率，以及学生模仿这些差异后能否多认对动作。

## 从哪里开始

**[论文问题与主表](docs/本科112_研究贡献.md)**　轻量学生需要知道教师给每条视频的精确分数吗？12 个种子下，按类共享教师分数、每片增加一位高低档标记、恢复逐片精确分数的第 30 轮 macro-F1 分别为 76.23%、76.09%、76.16%。一位标记没有提高最终平均 F1。精确分数的排序略好，未校准的概率损失更高。[共享表与原均值规则的差别](experiments/video_kd_pilot/training_audit_20261212/ASSIGNMENT.md) · [按轮次、种子查看](experiments/video_kd_pilot/training_audit_20261212/training-report.html)

**[训练、过拟合与重新分组复核](experiments/video_kd_pilot/training_audit_20261212/README.md)**　逐片蒸馏通常让学生更好地区分正负短片的先后，默认分类的提升很小。全帧筛查发现 7 对连续重叠，5 对在原四折跨边界。保守合并后，KD 相对硬标签 CE 的 AUC 平均高 0.41 点，10/12 个种子、4/5 套划分和 16/20 个折同向。macro-F1 平均高 0.18 点，6/12 个种子同向。两种训练都有概率过拟合。[教师分数与学生训练](experiments/video_kd_pilot/training_audit_20261212/MECHANISMS.md) · [前期 UCI HAR 的按人复核](experiments/video_kd_pilot/training_audit_20261212/UCI.md)

**[一图读懂论文](docs/本科112_一图读懂论文.md)** · [实验与证据索引](docs/112_实验进展.md) · [由硬标签学生给同档片排难度的消融](experiments/video_kd_pilot/confidence_tiers/student_order/README.md) · [RLVS 预训练教师实验](experiments/video_kd_pilot/pretrained_teacher/README.md) · [原视频教师的三库结果](experiments/video_kd_pilot/grouped_v2/thesis_results.csv)

## 多分类惯性活动识别延伸

[研究总览与阶段索引](studies/kd_joint_20261220/README.md) · [机制与算法](studies/kd_joint_20261220/phase8/FRAMEWORK.md) · [外部验证](studies/kd_joint_20261220/phase9/README.md) · [审稿自查](studies/kd_joint_20261220/phase9/REVIEW.md)

四个开发库 61 人等权，共享非真类比例比完整蒸馏高 0.66 个宏 F1 点。外部 UTD-MHAD 的 CNN 和 GRU 均复现了真实人员约束对固定偏好响应的抑制，分类增量随架构而变。视频与惯性分开报告。原多模态预处理研究独立开展。

## 历史材料

[旧视频复核](experiments/video_kd_pilot/confidence_tiers/review_dec12/README.md) · [多传感器教师实验](studies/har_distillation_20261220/README.md) · [初期合并建议](studies/kd_joint_20261220/history/joint_review.md)

<details>
<summary>早期传感器研究与学习材料</summary>

| 用途 | 入口 |
| --- | --- |
| 在本机训练或复现实验 | [Windows HAR 环境与 CUDA 入口](docs/HAR环境.md) |
| 查看少标注时教师软概率能否超过硬伪标签 | MotionSense 低标注验证（本机 `experiments/label_budget_kd/README.md`） · SelfHAR 精读（本机 `docs/少标注蒸馏_文献精读.md`） |
| 判断怎样缓解过拟合、什么样的蒸馏差距值得追 | 原论文精读与本地配对实验（本机 `docs/提示词1_过拟合与蒸馏效应.md`） |
| 检查增加 MotionSense 训练数据对两种手机场景的影响 | [五类联合训练与蒸馏对照](experiments/uci_motion_kd/README.md) |
| 查看前期 UCI 的测试成绩、逐人误差与 CPU 延迟 | [UCI HAR 正式结果](experiments/uci_kd_thesis/正式测试结果.md) · [训练与复现入口](experiments/uci_kd_thesis/README.md) |
| 查阅早期 1D CNN 研究方案 | [传感器研究框架](docs/本科论文研究框架_1D_CNN与知识蒸馏.md) |
| 阅读前期选题与学习笔记 | [早期选题记录](docs/选题决定与学习起点.md) |
| 比较选题及单人实施条件 | [研究方向总览](docs/HAR_研究方向总览.md) |
| 看动作切换时两种教师怎样影响学生 | 11 月 28 日独立核对与选题判断（本机 `docs/窗口标签与动作切换_独立核对.md`） · Pro 原报告（本机 `studies/har_policy_20261127/research/round6_policy/report/HAR_KD_independent_review_20261127.md`） |
| 查看排期 | [毕业论文十二周进度计划](docs/毕业论文十二周进度计划.pdf) |
| 比较 UCI HAR 的补充训练数据 | [MotionSense 与 PAMAP2 英文会议简报](docs/MotionSense_and_PAMAP2_comparison.pdf) · [本地数据与下载来源](data/README.md) |
| 了解已有结果 | [11 月 26 日研究进展](studies/har_cnn_20261126/output/har_cnn_20261126/HAR_1D_CNN_研究进展_20261126.pdf) · [汇总数据](studies/har_cnn_20261126/output/har_cnn_20261126/analysis_summary.json) |
| 阅读 UCI HAR 训练代码 | [run_cnn.py](studies/har_cnn_20261126/research/round5/cnn_experiments/run_cnn.py) · [实验协议](studies/har_cnn_20261126/research/round5/cnn_experiments/protocol.md) |
| 阅读 MotionSense 训练代码 | [run_motionsense.py](studies/har_cnn_20261126/research/round5/motionsense_experiments/run_motionsense.py) |
| 查看依赖、数据准备与复现命令 | [11 月 26 日 UCI HAR 与 MotionSense](studies/har_cnn_20261126/README.md) · 11 月 27 日 OPPORTUNITY 训练与连续评价（本机 `studies/har_policy_20261127/research/round6_policy/README.md`） |
| 开始新实验 | [experiments/](experiments/) |

</details>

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
