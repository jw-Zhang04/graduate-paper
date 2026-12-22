# 知识蒸馏的因素与交互排查表

[整网实验及结论](README.md) · [各组因素方案](protocol.md) · [完整对比表](results/contrasts.csv)

本次从 8 篇综述出发，按会改变实验解释的变量追查原论文。检索领域包括图像分类、语音、时序、跨模态、可穿戴传感器和语言模型。关键词覆盖 knowledge distillation survey、teacher–student architecture、statistical perspective、capacity gap、augmentation consistency、modality gap、temperature、long tail、teacher errors、domain shift。优先选有明确对照、机制推导或可迁移干预的研究，区分预印本与正式发表。部分论文只据摘要或可访问段落提取问题。本表为定向文献梳理，不是按数据库穷举的系统综述，不估计某种现象在所有任务中的发生率。

## 八篇综述各补了哪一块

| 综述 | 用于本研究的判断 |
|---|---|
| [Gou 等，Knowledge Distillation: A Survey](https://arxiv.org/abs/2006.05525) | 分开响应、特征、关系三类知识，区分离线、在线和自蒸馏。本轮直接检验的范围是离线输出蒸馏。 |
| [Hu 等，Teacher-Student Architecture for Knowledge Distillation](https://arxiv.org/abs/2308.04268) | 将教师和学生的观察能力、表示方式、架构与优化目标分开。三轴与六轴只能检验其中一部分。 |
| [Mansourian 等，A Comprehensive Survey on Knowledge Distillation](https://arxiv.org/abs/2503.12067) | 从温度、分数尺度和投影等具体手段反查原方法。将温度与监督权重放在同一个实验里。 |
| [A survey on knowledge distillation: Recent advancements](https://doi.org/10.1016/j.mlwa.2024.100605) | 将多教师、跨模态、有限数据和其他压缩手段分开。交叉打分的三个教师只轮流生成训练目标。 |
| [Liu 等，Theoretical Perspectives on Knowledge Distillation](https://doi.org/10.1002/wics.70049) | 标签平滑、经验风险正则化、信息传递是不同解释。要看分类、概率质量和对输入变化的响应能否同时改善。 |
| [Liu 等，Data-Free Knowledge Transfer](https://arxiv.org/abs/2112.15278) | 把传递数据的来源和目标域覆盖放进设计。受试者和录制的变化应分开计算。无原始数据的生成方案不直接外推到本任务。 |
| [Xu 等，A Survey on Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2402.13116) | 借用数据增强与蒸馏共同设计的思路，区分多份教师信号的平均信息和逐次精确对应。生成任务专有的解码现象不作 HAR 证据。 |
| [Knowledge distillation in deep learning and its applications](https://pmc.ncbi.nlm.nih.gov/articles/PMC8053015/) | 把参数量、准确率及部署代价纳入评价。同一个学生在此控制了推理结构，训练成本仍然不同。 |

## 逐项核查

“本轮”指新增训练中直接改变过的因素，“旧证据”指此前实验或本轮复算，“线索”表示只能定位关联或有伴随变化，“待测”表示当前没有单独识别。各项可能相关，不能将 32 行当作独立变量直接相加。F1 差值单位为点。

### 一、教师和学生能提供、接收什么信息

| 编号与因素 | 文献提示 | 本地证据与下一步判别 |
|---|---|---|
| 01 教师识别能力 | [Cho 与 Hariharan](https://arxiv.org/abs/1910.01348)指出教师精度与教学效果可能脱节。 | 本轮。六轴原窗 E 比三轴高 1.735 / 0.904。教师交叉打分的加权正确率也从 80.10% 升至 87.84%。不能把收益单独归给角速度。 |
| 02 教师概率质量 | [Menon 等](https://proceedings.mlr.press/v139/menon21a.html)从概率估计的偏差和方差分析教师价值。 | 线索。真实标签概率与熵已存档。校准要在内层未见人拟合并独立评价。改变共同温度没有隔离教师校准。 |
| 03 教师过拟合与取分方式 | [Cho 与 Hariharan](https://arxiv.org/abs/1910.01348)讨论教师提前停止。 | 旧证据。在 MotionSense 上评分教师排除训练目标所属人员折及外层测试折。树教师没有神经网络式轮次。深度教师需分别核对拟合期和选轮损失。 |
| 04 教师类型及归纳偏好 | [Hu 等](https://arxiv.org/abs/2308.04268)梳理异构表示。 | 旧证据。[旧 MotionSense 树与深度教师](../../phase2/order/MOT/effects.csv)的 E−D 为 +0.382、−0.664，E−H 均为负。协议已改变，仅是教师和知识内容可能交互的线索。 |
| 05 学生观察不到的模态 | [C2KD](https://openaccess.thecvf.com/content/CVPR2024/papers/Huo_C2KD_Bridging_the_Modality_Gap_for_Cross-Modal_Knowledge_Distillation_CVPR_2024_paper.pdf)讨论模态差异。[惯性传感器蒸馏](https://www.sciencedirect.com/science/article/pii/S0020025523006588)研究减少输入信号。 | 本轮。取消教师陀螺仪没有消除 E−H 降幅。树输入维数和随机选特征过程同时改变，尚未固定教师质量。 |
| 06 教师数量、多样性及分歧 | [语音识别的集成蒸馏](https://www.isca-archive.org/interspeech_2016/chebotar16_interspeech.html)使用多声学模型。 | 线索。诊断使用三个部分共享训练人的教师投票，每个训练窗只接受一个教师目标。没有试验集成平均相对单教师的收益。 |
| 07 学生容量与师生容量差 | [Cho 与 Hariharan](https://arxiv.org/abs/1910.01348)提出容量失配，[Stanton 等](https://papers.neurips.cc/paper_files/paper/2021/hash/376c6b9ff3bedbbea56751a84fffc10c-Abstract.html)还发现优化因素。 | [已核查](../capacity/README.md)。两库三种宽度、各自 CE 和同轨迹 900 步。训练拟合改善，高权重原窗 E−H 没有对应回升。 |
| 08 学生架构和时序处理 | [跨域时间序列蒸馏](https://www.ijcai.org/proceedings/2023/496)关注部署域变化。 | 旧证据。[UTD 两架构](../../phase9/README.md)的 H−E 为 CNN −0.289、GRU +0.775。人员相同且协议不同，不能替代当前学生上的容量实验。 |

### 二、传递数据与训练窗口

| 编号与因素 | 文献提示 | 本地证据与下一步判别 |
|---|---|---|
| 09 原始训练覆盖及数据量 | [Frank 与 Davis](https://arxiv.org/abs/2411.12817)研究传递数据的选择。 | 旧证据。训练人全部录制已用于当前性能实验。历史等步数 UTD 数据池变更能改变基线。留同人复录的机制子集单列，不能直接和现主表合并。 |
| 10 人员、设备、录制的分布差异 | [时序域迁移研究](https://www.ijcai.org/proceedings/2023/496)提示分别处理训练与部署域。 | 旧证据。原评分与其余录制在同人中比较，均严格留出测试人，未测试新设备或新招募者。两批差值的差可在人内计算。 |
| 11 训练和评分窗口重复 | [学生拟合与迁移数据](https://papers.neurips.cc/paper_files/paper/2021/hash/376c6b9ff3bedbbea56751a84fffc10c-Abstract.html)提示考虑数据生成方式。 | 已核对。按人隔离，窗口步幅 100、长度 100。相邻窗口仍共享动作与录制状态，种子和窗口均不当作独立受试者。 |
| 12 错标、时间错位与动作过渡 | [多传感器 HAR](https://www.sciencedirect.com/science/article/pii/S0020025523006588)提示检查同步输入。 | 待测。使用同一原始采集行，无法由三位模型同错认定标签有错。需按录制原始时间和采集标注独立核查，不能让教师改写评测真值。 |
| 13 类别与人群失衡 | [Teacher’s pet](https://arxiv.org/abs/2106.10494)报告子群误差传播。 | 旧证据。损失按人和动作逆频率加权，批内再归一，六类宏 F1 也按人平均。上轮按人 +0.0434、按窗 −0.0140 是两个不同问题。 |
| 14 教师与学生增强是否同步 | [Beyer 等](https://arxiv.org/abs/2106.05237)研究输入一致性及训练预算。 | 本轮。same−raw 衡量整个评分改动，same−shift 控制每窗的教师目标集合。不能直接把视觉研究的结论搬到本任务。 |
| 15 增强引入的标签平均与波动 | [可穿戴传感器 Mixup 与蒸馏](https://arxiv.org/abs/2502.00779)研究增强与软标签联用。 | 本轮。固定同窗多次增强的均值已保留改善。未检验 Mixup，当前仅使用旋转和时间重采样，不能区分两种变换的单独效果。 |
| 16 困难样本、错类频率与噪声 | [按教师对错分组的蒸馏](https://www.sciencedirect.com/science/article/abs/pii/S0952197625027277)给出可检验分组。 | 旧证据。[同段频率复算](../../review_blind/README.md)中 K→E 涉及正误的净转向为 120，期望 117.88。共同困难、错类先验及额外对应要分别衡量。 |

### 三、软标签里有什么，损失到底放大了什么

| 编号与因素 | 文献提示 | 本地证据与下一步判别 |
|---|---|---|
| 17 类间先验与逐样本知识 | [Understanding and Improving Knowledge Distillation](https://arxiv.org/abs/2002.03532)讨论正则化、类别关系和样本难度。 | 本轮。D−CE 仅是换用类共享软目标的组合效果，需对照 LS。D 与 LS 的 NLL 可以差很大，即使 F1 接近。 |
| 18 真类置信度 | [DKD](https://arxiv.org/abs/2203.08679)把真类与其他类别分开。 | 本轮。H−D 在其他录制的四个温度与权重组合均负。沿这个恢复顺序，逐窗真类概率是独立值得追查的损失来源。 |
| 19 非真类条件比例 | [DKD](https://arxiv.org/abs/2203.08679)分析非真类损失的耦合。 | 本轮。E−H 只改变非真类分配。降低权重后该项代价变小。H 和 E 是目标替换，不能声称复现了 DKD 的独立损失权重。 |
| 20 错窗与对窗来源 | [分组蒸馏研究](https://www.sciencedirect.com/science/article/abs/pii/S0952197625027277)直接处理两类样本。 | 旧证据。[Wm−Rm](../reliability/README.md)两个评分集接近零。重新计算 E−W−R+G，未发现稳定交互。没有证明两类监督等效。 |
| 21 次选身份、强度和长尾分配 | [类别关系与样本信息](https://arxiv.org/abs/2002.03532)可在固定均值后继续细分。 | 旧证据。K 固定最强非真类集合，不能保证软目标首选和余下排序均固定。E−K 同时恢复强度和尾部。下楼窗的两类比例已做局部干预。 |
| 22 跨动作传递 | [子群误差传播](https://arxiv.org/abs/2106.10494)提示追踪差异化代价。 | 旧证据。[K、A、B、E](../cross_action/README.md)直接分离监督来源。相对分差近似相加，F1 的交互随录制反向。单独下楼对最终预测的因果贡献仍未隔离。 |
| 23 温度与分数尺度 | [原始 KD](https://arxiv.org/abs/1503.02531)、[Logit Standardization](https://arxiv.org/abs/2403.01427)讨论温度与尺度。 | 本轮。T 同时改变树概率的幂变换和学生 softmax。T² 校正不能强制每窗梯度等大。未测两端不同温度。 |
| 24 软硬监督权重与梯度竞争 | [DTO-KD，ICLR 2026 图 1、式 (7)–(9)](https://proceedings.iclr.cc/paper_files/paper/2026/file/e546ce4230c15bc422a500bb47b341ea-Paper-Conference.pdf#page=2)区分梯度方向冲突和幅度主导，用任务与蒸馏两项对数损失的梯度组合决定更新。 | 本轮。α 从 0.50 降至 0.25 的配对效应和 α×内容交互可直接测量。没有直接证明梯度冲突是唯一成因。 |
| 25 标签平滑与教师正则化 | [Müller 等](https://arxiv.org/abs/1906.02629)研究训练教师时的标签平滑，[Yuan 等](https://arxiv.org/abs/1909.11723)探讨 KD 与标签平滑的联系。 | 旧证据。已有 LS 是学生正则化，树教师未用 LS。两者不能混为一个变量。 |
| 26 损失方向和表示层次 | [CRD](https://arxiv.org/abs/1910.10699)研究表示结构，[分离式蒸馏](https://www.sciencedirect.com/science/article/abs/pii/S0952197625027277)讨论散度选择。 | 待测。当前统一用正向交叉熵。树无同构卷积层，改成特征或关系蒸馏会同时改变可用知识与训练成本，暂不与本轮合并。 |

### 四、优化过程与研究结论能否推广

| 编号与因素 | 文献提示 | 本地证据与下一步判别 |
|---|---|---|
| 27 预算、早停与训练阶段 | [Beyer 等](https://arxiv.org/abs/2106.05237)讨论训练时长，[CTKD](https://arxiv.org/abs/2211.16231)随训练调整温度。 | 旧证据。对齐原内层 18 个时点，E−H 在 17 个时点为负。各法早停与固定预算单列。新格没有重复调选停止点。 |
| 28 优化器、批构成与更新历史 | [Stanton 等](https://papers.neurips.cc/paper_files/paper/2021/hash/376c6b9ff3bedbbea56751a84fffc10c-Abstract.html)提示拟合差异可能来自优化。 | 线索。已有 990 批 K 轨迹单步回放。固定种子、批次和优化器配方，参数及动量随训练分化。未对比 AdamW 和 SGD。 |
| 29 初始化、随机增强与教师随机性 | [不确定性传播预印本](https://arxiv.org/abs/2601.18909)区分多种随机来源。 | 线索。六种子同时改变初始化、批次、增强和 dropout。教师随机种子固定。六个方向一致是训练重复性，不能代替新受试者验证。 |
| 30 模仿、分类与校准 | [Nagarajan 等](https://proceedings.neurips.cc/paper_files/paper/2023/hash/12d286282e1be5431ea05262a21f415c-Abstract-Conference.html)研究偏离教师和泛化的关系。 | 本轮。共同报告 F1、NLL、动作召回、竞争分差。NLL 包含校准与判别等因素，不等于纯校准误差。余弦也不等于越过判决边界。 |
| 31 部署资源与训练代价 | [模型压缩评价综述](https://pmc.ncbi.nlm.nih.gov/articles/PMC8053015/)强调大小与精度。 | 本轮学生推理结构相同。同步评分、缓存多视图、固定均值的训练成本不同。没有测量真实设备功耗、时延或量化影响。 |
| 32 选择偏差和跨任务复现 | [综述中的迁移与适用任务](https://arxiv.org/abs/2308.04268)提醒不同体系的任务与目标不同。 | [已有跨人复核](../capacity/README.md)。WISDM 手机五动作 48 人复现高权重 E−H 的方向。原宽上 E 更接近参考教师，分类反而下降。尚不能推广到所有活动库或二分类。 |

## 后续两项核查

1. **学生容量和优化预算。** [同架构加宽](../capacity/README.md)提升了完整蒸馏的绝对成绩，H、CE 也提高。双宽与原宽 E−H 的交互区间均跨零。
2. **跨人复核。** [WISDM 实验](../capacity/protocol.md)在评分前固定人员、动作与更新次数。它可以检验监督内容和跨人分类关系，楼梯标签合并上下行，无法复核原来的单向误判。

不对每项因素都叠加新方法。在线蒸馏、自动生成数据、语言模型解码或多教师投票要改变任务定义，目前只作为文献边界。
