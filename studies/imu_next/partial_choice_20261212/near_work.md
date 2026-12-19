# 哪些结论已有先例，本文还能贡献什么

2026-12-13 复审。[开发实验](development.md)和[训练窗分解](training_sources.md)的问题是，同一份辅助声音被训练用过时，两套加速度处理各自从中受益多少。固定一段模型未见的动作，再交叉分配声音，才能把动作的训练经历固定下来。[Amini 等的 EEG 预印本](https://arxiv.org/abs/2612.07565)已经把重复试次、候选排名与独立场次的选型代价连起来。论文应突出[未训练动作上的声音来源](crossed.md)。下表列出其他三项直接相关工作。

| 已经做到哪一步 | 对本研究的约束 |
|---|---|
| [Shin 等，Interspeech 2026](https://www.isca-archive.org/interspeech_2026/shin26_interspeech.html)在[作者稿 §3.4、表 2](https://arxiv.org/pdf/2606.24164#page=3)固定 NeuroHeed 和测试音频，只把 EEG 换成同一试次内相距至少 30 秒的另一段。目标说话人识别准确率从 86.90% 变为 86.60%。另将 EEG 与音频按整次试验错配后重训，得到 86.81%。 | 冻结模型、保留主输入、单换伴随信号以检验试次记忆，已有直接示范。本文追踪伴随信号和训练块到底共享几帧，并同时比较主输入的两种预处理。 |
| [Luo，2026，§3.1–4、表 1–3](https://tvim.su/files/journal/tvim_2026_1.pdf#page=100)在 67 个语音刺激、17 位听者的语音与 EEG 分类中，随机分行和按刺激分组时，音频身份重合率分别是 1 和 0。固定阈值时，随机分行相对留刺激的宏 F1，后期融合高 11.40 点，残差门控仅高 0.06 点。另做模态打乱和训练标签打乱。 | 共享音频身份可让不同融合器受益程度不同，这一点已有实证。该文改变分折和拟合材料。本文在每个已拟合流程中固定目标动作，只改声音位置，以同一批动作衡量跨传感器的候选分差。 |
| [Kostolani 等，Frontiers in Computer Science 2026，§3.2.3、§3.4、图 6](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2026.1873283/full)在 OPPORTUNITY 五台 IMU 上改变各设备的时差。实验二按人留出，用同步数据拟合，在验证端改变偏移量和设备分配，比较不同架构的耐受性。 | 时间错位、分配和不同模型敏感性在 HAR 内也有先例。该文操纵设备间同步程度。本文控制同人同类每对录制的 83/0 帧分布，交换复用对象。扣除无训练中窗对照后范围跨零，宜作为[条件性结果](source_tests.md)。 |

## 两项方法须直接给出来源

- **打乱标签后识别来源。** [Chaibub Neto 等，图 1–2 与讨论](https://www.nature.com/articles/s41746-019-0178-x.pdf)已经用随机森林和按人置换，保留同一人的训练与测试记录共用的随机标签。作者还指出，单人单标签的检验不能直接套到一人多类的 HAR。[White 与 Power，§2.1.3、表 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346713/)比较整次试验随机化与逐样本随机化，给出了更接近的对照。本轮以录制为置换单位，用同一录制的三个窗共享一个随机标签，检验两种处理的相对变化能否保留。不能据此计算真实识别中记忆所占的比例。
- **按训练样本还原类别概率。** [Boström，§2.1 式 1–4](https://arxiv.org/pdf/2311.14581#page=3)给出训练样本在测试叶内的归一化次数，再跨树平均。[Rosaler 等，式 3](https://arxiv.org/pdf/2310.12428#page=2)明确写出按类别指示量展开预测概率的公式。本轮在未自助抽样的 ExtraTrees 上按实际训练权重计算，将同一录制中窗、同人同类另一段和其他人的同类窗分开，再比较两种加速度处理的变化。**约 86% 指同一中窗分量的变化占真类平均概率分差变化的比例。** 删除训练窗重训的效果以及宏 F1 的贡献率都不能由这个比例推出。[本地核验方法](vote_protocol.md)

**检索边界。** 本轮以英文网页及 arXiv 全文定向检索，组合 wearable HAR、sensor desynchronization、train–test overlap、EEG–audio pairing、trial-level randomization、identity confounding、random forest proximities、example-based explanations 等词，回看论文方法与表格。所核原文中，尚未找到将同一目标动作、伴随训练帧重合量、另一通道的预处理选择和按训练录制分解的概率差一并检验的工作。这个判断仅覆盖本次核读范围。先前已核对的 EEG 排名、音频查重等文献见[前期资料](../acoustic_reuse_20261210/novelty_literature_zh.md)。
