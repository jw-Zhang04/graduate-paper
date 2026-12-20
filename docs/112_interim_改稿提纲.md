# JC4000 中期报告改稿提纲

**正式项目**　Knowledge Distillation for Lightweight Human Activity Recognition (#112)  
**建议英文拟题**　The Role of Clip-Specific Teacher Targets in Lightweight Video Fight Recognition  
**研究问题**　Does a lightweight video student classify more clips correctly when it receives a separate teacher score for each training clip? How do changes in ranking translate into corrections and new errors?

这是供学生改稿和与导师讨论的方案。已知导师支持在既有思路上做可解释的改动。当前具体视频题目仍待商定。已有数据准备、训练和评分为 Codex 运行的先导；个人工作用将来时写明要复现、核对和解释什么。

[本科与期刊的衔接](../studies/kd_joint_20261220/CONTRIBUTIONS.md)　以下按视频拟题整理。讨论部分可从二分类的局限引出多分类中剩余概率如何分配，人员偏好机制留给期刊研究。若最终选用惯性数据，需相应更换数据、划分和先导表格。

## 按学校模板组织正文

| 英文栏目 | 建议写入报告的内容及证据 |
|---|---|
| Title and identification | 标题下列姓名、学号、专业、Aberdeen 邮箱和模板单位。保留正式项目名，具体拟题说明做何种蒸馏研究。 |
| Introduction | 部署时只运行小模型。教师会给同类短片不同分数，为何值得保留这种差别？用 UCI HAR 一句交代动机，引用视频难度自适应与同类换分先例，再说明增加置信档中间条件的理由。[文献与方法出处](../experiments/video_kd_pilot/confidence_tiers/transfer/README.md) |
| Goals | 在相同学生和推理预算下，比较逐片蒸馏、硬标签、类别共享及一位分档共享。检查哪些视频改变判决，纠正了多少旧错，又新增多少错误。 |
| Methodology | 924 条 RLVS 开发片按 54 个素材组分为 F–J 五套四折。各训练折内按类别、视图建共享表，分档组额外按高低档建表。固定学生、配对初始化、批次顺序和第 30 轮。三个蒸馏条件使用相同温度和权重。主指标为阈值 0.5 的 macro-F1，辅以 AUC、NLL 和判决变化。按模型等权，报告跨种子与素材组的不确定性。[共享条件](../experiments/video_kd_pilot/training_audit_20261212/ASSIGNMENT.md) · [复现说明](../experiments/video_kd_pilot/training_audit_20261212/REPRODUCE.md) |
| Resources Required | 已有 Windows、RTX 4060 Laptop、共享 Python 3.11/PyTorch CUDA 环境、PyAV、三库短片清单、冻结权重及逐片预测。写清 RLVS 的 violence/non-violence 与 OWF、Hockey 的 fight/non-fight 标签。 |
| Risk Assessment | 关联素材整组隔离，保留跨折重叠审计记录。训练损失下降时检查验证 NLL 是否回升。各方法使用共同轮次，避免按折外成绩挑轮次。旧分组的标签平滑、209 片留出及 OWF、Hockey 只能说明原方案的表现。 |
| Timetable | 使用下图和下面的依赖关系。进度条专指学生本人工作。模板内 2023 年日期为示例。 |
| References | 正文按论点引用 KD 原论文、数据集原论文或作者说明，以及实际用到的相关方法。用自己的 BibTeX 条目替换模板中的示例。 |

## 可用于 Introduction 末段的可行性证据

以下数字来自 Codex 完成的先导实验。学生可以据此交代可行性，用将来时陈述亲自复现的工作。

> An automated pilot grouped 924 RLVS development clips by source. At epoch 30, mean macro-F1 was 75.98% with hard labels, 76.23% with a shared teacher score per class and view, 76.09% with two confidence tiers per class, and 76.16% with clip-specific scores. Clip-specific scores improved mean ROC-AUC from 0.8541 to 0.8566 relative to class sharing. I will reproduce one fold, recompute the full table from saved predictions, and examine which changes in ranking lead to corrections or new errors.

每种方法有 12 个种子 × 5 套划分 × 4 折，共 240 个模型。每条片只由留出其素材组的模型评分。逐片蒸馏相对硬标签的 F1 仅 6/12 个种子提高，不能据此宣称稳定优势或等效。[当前主表与过拟合检查](本科112_研究贡献.md) · [旧分组换分与外测索引](112_实验进展.md)

## 个人任务、依赖与里程碑

| 有效周 | 输入、依赖与阶段产物 |
|---|---|
| 1–2 | 核对标签、清单与实验归属，跟踪一条 RLVS 视频从输入到教师输出的过程。第 1 周动笔，完成动机与研究问题。 |
| 2–4 | 划分核对后，用同一学生种子复现一折的硬标签和三种蒸馏条件。展示同一条训练片在三种条件下收到的分数。 |
| 4–6 | 从保存的折外预测复算全表，注明亲自重训和只复算的部分。完成方法与结果章节。 |
| 6–8 | 分解排序变化和纠错，说明过拟合、分组和跨来源限制。以多分类的开放问题结束讨论。第 8 周交核心章节征求反馈。 |
| 8–10 | 从预测复算表格、核对等预算比较及引用，整合反馈，第 10 周完成整稿。 |
| 11–12 | 检查脚本、数据清单与引文，修改并整理可提交版本。 |

沿用原约定的 16 日起算、寒假暂停、12 个有效周。第 8、10、12 周是个人项目节点。课程要求先与导师商定，经 MyAberdeen 以 PDF 附件提交，正式截止日待查课程提交页面。建议排版为第 1 页题目、动机与目标，第 2 页方法与先导证据，第 3 页资源、风险与应对，第 4 页时间表与参考文献。整体最多 4 页 A4，使用指南指定的 11 pt 无衬线或 12 pt 衬线字体。

课程指南见本机 `interim report files/The Interim Report Guidelines.pdf`。[旧版甘特图](112_interim_gantt.png)与[原 TeX](112_interim_gantt.tex)保留换分及外测计划，当前讨论以表中任务为准。
