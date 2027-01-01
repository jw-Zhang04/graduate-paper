# 轻量惯性人体活动识别与知识蒸馏

**2027-01-02 研究进展**　[三库收益来自哪些动作](studies\kd_joint_20261220\validation_20261229\h2_h3_20270101/GAIT_GAP.md) · [下楼时间结构与逐窗监督分解](studies\kd_joint_20261220\validation_20261229\h2_h3_20270101/PMS_IMPACT.md) · [人体与手机建模导航](studies\kd_joint_20261220\validation_20261229\h2_h3_20270101/README.md)

**[当前研究框架、待验证假设与选型依据](studies/kd_joint_20261220/validation_20261229/THREE_DATASETS.md)** · [原四阶段复盘](studies/kd_joint_20261220/validation_20261229/REVIEW_20261230.md) · [实验方案](studies/kd_joint_20261220/validation_20261229/README.md) · [研究索引](studies/kd_joint_20261220/README.md)

[三轮研究综合](studies/kd_joint_20261220/validation_20261229/REPORT_20261230_三轮研究客观综合.md) · [独立复核与勘误](studies/kd_joint_20261220/validation_20261229/dot_review_20261230/README.md) · [近距动作配对数据](studies/kd_joint_20261220/validation_20261229/dot_review_20261230/boundary_check.csv)

**主方法待定。** 研究训练时的角速度信息如何帮助仅使用加速度的轻量 CNN 识别新用户动作。MotionSense、WISDM 507、AICOS-HAR 各自按人留出，主表共 94 人。去重力的 KU-HAR 单列。6.8K 重点检验共享动作关系，25K 继续检验逐窗监督能否兼顾识别和概率质量。

同宽学生的[独立选参比较](studies/kd_joint_20261220/validation_20261229/PERFORMANCE_RESULTS.md)衡量训练方案的收益，[固定预算对照](studies/kd_joint_20261220/validation_20261229/FIXED_RESULTS.md)检验收益来源。两份原始报告保留四库开发阶段口径。三库结果和新候选的源端先导分开见[当前研究框架](studies/kd_joint_20261220/validation_20261229/THREE_DATASETS.md)。

## 早期人员偏好与纠错研究

六轴教师同时看到加速度和角速度，部署端的三轴学生只看加速度。**学生能学到哪些人员相关的混淆偏好，又能给新用户纠正多少错误？**

**[总体框架、两项创新与四项贡献](studies/kd_joint_20261220/CONTRIBUTIONS.md)** · [实验索引与沿革](studies/kd_joint_20261220/README.md) · [机制证据与反例](studies/kd_joint_20261220/mechanism_20261222/README.md) · [复算与数据范围](studies/kd_joint_20261220/mechanism_20261222/reproduce.md)

学生更容易学到配回本人的平均混淆差异。树教师下恢复这套差异，五库平均宏 F1 下降 0.819 点。同一批人换深度教师后，三库平均代价减轻 0.689 点，主要来自更少破坏原有正确判断。

[保留纠错实验](studies/kd_joint_20261220/mechanism_20261222/correction/README.md)以硬标签学生为参照。把完整蒸馏换为投影，四库树教师下的改错频率由 5.272% 降至 4.740%，总纠错频率由 4.237% 变为 4.460%，其中保住了 78.66% 的原纠错。定向保护未显示额外收益。双学生能保住更多原纠错，平均宏 F1 仍未超过单独使用投影学生。

[云端数学实验、dot 幅值先导与本地训练复核](studies/kd_joint_20261220/review_20261226/README.md)补充了输入尺度和过拟合的适用边界。原 UCI HAR 学生读取九路信号，成绩单列。

## 前期研究

本科与期刊研究共用上述惯性 HAR 主线。#112 正式题名以学校确认为准。RLVS 视频研究提供了分数交换和逐次纠错的分析思路，保留原协议和原题名供追溯。视频结果单列。

[视频研究贡献](docs/本科112_研究贡献.md) · [视频实验索引](docs/112_实验进展.md) · [重叠分组与过拟合复核](experiments/video_kd_pilot/training_audit_20261212/README.md) · [共享与分档](experiments/video_kd_pilot/training_audit_20261212/ASSIGNMENT.md) · [预训练教师](experiments/video_kd_pilot/pretrained_teacher/README.md) · [多传感器教师](studies/har_distillation_20261220/README.md)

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
