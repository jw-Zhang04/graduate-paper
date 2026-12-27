# 主流蒸馏基线的选择依据

2026-12-27 · [四库公平比较](fair_kd/README.md) · [事前协议](fair_kd/protocol.md)

经典 KD 是主要对照。DKD 检验真类与错类分解，DIST 检验批内关系，BTKD++ 检验教师误判修正。三者使用本项目的输出级适配，具体超参数以协议为准。早期固定配方与两库辅助实验不参与主表排名。

## 2024–2026 年的论文实际比较了什么

按作者实验表、图及方法逐项核对。定向检索覆盖可穿戴 HAR、多传感器迁移和通用蒸馏。同一研究组的论文有延续关系，检索词包含 KD。下列实例能回答是否仍在用，不能估计使用比例或排名。只报告论文明确提供的对照，不默认所有横向表格数据均由作者重新训练。

### 可穿戴 HAR

| 来源与定位 | 实验做法 | 对本研究的启示 |
|---|---|---|
| [Biomimetics 2026，语言语义辅助蒸馏](https://www.mdpi.com/2313-7673/11/10/729)，表 2–4、图 6–7 | 明确使用硬标签 CE 加同温、温度平方补偿的 KL。GENEActiv、PAMAP2 均取温度 4，软权重分别为 0.7、0.99。图 6 直接报告相对 Vanilla KD 的增益，图 7 比逐动作 F1。另有从零训练、AT、SP、SimKD、DIST 等。 | 最直接的当代先例。可以围绕经典 KD 作增益图，主表同时保留无教师和更强的对照。 |
| [Sensors 2025，图像表示引导的可穿戴时序蒸馏](https://www.mdpi.com/1424-8220/25/20/6396)，表 2–4 | 方法写出温度平方乘 KL。比较单教师普通 KD、不同教师表示、多教师和其他蒸馏方法。PAMAP2 使用留一人验证。 | 可以借用同人群、同学生更换教师的实验框架。这篇与上一项有作者重合。 |
| [EPJ Data Science 2024，拓扑特征的鲁棒性](https://link.springer.com/article/10.1140/epjds/s13688-024-00512-y)，第 4.1–4.2 节 | 作者明确实现标准 KD、AT、SP 以及多教师方法，分析从零训练和不同教师表示。 | 标准 KD 同时服务于方法比较和教师信息来源分析。该文也有共同作者。 |
| [TSAK，ICPR 2024](https://arxiv.org/pdf/2408.14146#page=8)，式 1、图 4、表 4 | 单手加速度学生对照无蒸馏、普通 Logit、特征和语义蒸馏。式 1 使用教师学生同温 KL，未显式乘温度平方，α 乘硬标签项。 | 传感器缩减场景相近。不能直接照搬 α 或把其多测点任务等同于同测点六轴转三轴。 |
| [HMKD，IEEE TNNLS 2025](https://people.cs.nott.ac.uk/pszrq/files/TNNLS-2025.pdf)，表 IV–VI | HAPT、WISDM 和 UCI HAR 上比较纯 MLP、CNN 和单向 HUKD。表 VI 另列普通输出蒸馏 ResponseKD、FitNet、CC、CRD、RelaKD、DKD、MD、DMD、DIST、OFA。 | 主对照和机制消融分开看。作者明确称 ResponseKD 为普通输出蒸馏，HUKD 用于检验双向学习。 |
| [DIW，2026 年 8 月预印本](https://arxiv.org/pdf/2608.24904#page=8)，表 1–2 | 四 IMU 指导单 IMU。固定权重基线含输出和特征两项。另设平均权重匹配对照，汇集折外宏 F1 从固定权重的 57.16 提高到 59.93，动态方案为 63.85。 | 与我们最相关的反例。降低平均蒸馏强度也能改善成绩，需要区分降低强度和有针对性的知识选择。 |

### 通用蒸馏

| 来源 | 核对到的证据 |
|---|---|
| [IJCV 2026，BTKD++](https://link.springer.com/content/pdf/10.1007/s11263-026-02924-x.pdf)，表 3 | 另补核的期刊实例。ImageNet 上并列师生、Hinton 原始 KD、AT、CRD、ReviewKD、DKD、CTKD、EKD 等。LSKD 指 Sun 等的分数标准化。 |
| [CVPR 2025，What Makes a Good Dataset for Knowledge Distillation?](https://openaccess.thecvf.com/content/CVPR2025/papers/Frank_What_Makes_a_Good_Dataset_for_Knowledge_Distillation_CVPR_2025_paper.pdf#page=6)，表 4 | 比较教师的温度软输出、教师首选类独热标签以及平滑后的教师首选类。三种都依赖教师。 |
| [BicKD，2026 年 2 月预印本](https://arxiv.org/pdf/2602.01265#page=6)，表 II | 在 CIFAR-100 上同列教师、学生、KD、FitNets、RKD、SP、CRD、DIST 等。 |
| [CVPR 2026，Generalizable Knowledge Distillation 补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Lv_Generalizable_Knowledge_Distillation_CVPR_2026_supplemental.pdf#page=2)，图 9 | 在语义分割逐类别比较中列出 Vanilla KD、CWD、Af-DCD 和 GKD。适合参考呈现方式。 |
| [ICCV 2025，A Good Teacher Adapts Their Knowledge for Distillation](https://openaccess.thecvf.com/content/ICCV2025/papers/Qian_A_Good_Teacher_Adapts_Their_Knowledge_for_Distillation_ICCV_2025_paper.pdf#page=5)，表 1–2 | 在师生容量差、教师大小变化的比较中同时列 KD、DKD 等，交代使用的复现仓库。 |
| [ICCV 2025，Evidential Knowledge Distillation](https://openaccess.thecvf.com/content/ICCV2025/papers/Xiang_Evidential_Knowledge_Distillation_ICCV_2025_paper.pdf#page=6)，表 1–3 与图 3 | 比较经典 KD 和其他方法，并用 Vanilla KD 做表示与相关性可视化参照。 |
| [HACD，2026 年 11 月预印本](https://arxiv.org/pdf/2611.10672#page=9)，表 3 | 明确区分引用的 KD 和自己训练设置下的 KD*。ConvNeXt-T 到 DeiT-T 的两个数字为 72.99 和 81.21。这个差异说明训练设置会影响结论，不能与 HAR 直接比绝对分数。 |

## 这些论文把标签平滑作为独立基线吗？

前轮 12 篇和补核的 IJCV 论文中，所查主比较均未见单列与本项目 LS10 同类的无教师真标签均匀平滑。这个判断限于展示的对照，不能据此排除训练配方内部使用了平滑。两处缩写尤其容易误读，[Sensors 表 3 正文](https://www.mdpi.com/1424-8220/25/20/6396)与 [Biomimetics 表 6](https://www.mdpi.com/2313-7673/11/10/729)的 LS 均指从零训练。AID 式 5 讨论类别条件分布，也不能算单独训练的 LS10。

当研究问题直接涉及知识与平滑的区别时，有明确的相反先例。[Yuan 等，CVPR 2020，表 10–11](https://arxiv.org/pdf/1909.11723#page=8)单列了 LSR。表 10 在同一张表中比较普通训练、无教师方法、标准 KD 和标签平滑。对本研究而言，论文的比较对象由要检验的主张决定。
