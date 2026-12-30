# 原始论文交叉核验（2026-12-30）
本次由公开网页及InsightPro检索。下列内容是原创摘要与比较，不是论文原文重印。检索范围不穷尽；无匹配不是新颖性证明。

## 人体运动与惯性传感层
1. Lin et al., Muscle coordination of support, progression and balance during stair ambulation, J Biomech 2015, [DOI 10.1016/j.jbiomech.2014.11.019](https://pubmed.ncbi.nlm.nih.gov/25498364/)；已读原始摘要。15人运动捕捉和肌骨模型表明平地与楼梯支撑、推进的肌肉协同有区别；同类髋、膝、踝伸肌仍可参与不同运动。适合提出周期内动力学差异，不足以从手机推断具体肌肉作用。
2. Weiss et al., Can a single lower trunk body-fixed sensor differentiate between level-walking and stair descent and ascent in older adults? 2016 [原始摘要](https://pubmed.ncbi.nlm.nih.gov/27527394/)；17名老年人，下背部固定设备。测垂直/水平加速度比、步态规律性、旋转范围等；能区分不同活动，但单位置、特定人群，不是我们手机/腿部四库的直接证据。
3. Chen et al., Determining motions with an IMU during level walking and slope and stair walking, 2020 [原始摘要](https://pubmed.ncbi.nlm.nih.gov/31623527/)；30人左鞋IMU，足跟接触/离地角速度阈值对上楼结果较弱；联合加速度与陀螺仪深度模型提高部分动作分类。说明角速度事件与运动有关，不能迁移为所有设备都有同一收益。
4. Fadel et al., Differentiating Between Walking and Stair Climbing Using Raw Accelerometry Data, 2019 [原始摘要](https://pubmed.ncbi.nlm.nih.gov/32863979/)；32人、傅里叶与小波特征，研究不同位置和窗口长度，提出相对走路的标准化（公开正文检索摘要）。所以用加速度的频率形状区分步态早有前例。
5. Huang et al., Smartphone-Based Activity Recognition Using Multistream Movelets Combining Accelerometer and Gyroscope Data, 2022 [原始正文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9002497/) / [publisher](https://www.mdpi.com/1424-8220/22/7/2618)；读摘要和Methods、Results中的有关片段，4人、个性化模板，联合两传感器有时减少动态错分，慢走与楼梯的重叠存在；不能直接外推跨人模型的收益。
6. Alsaadi et al., Logical reasoning for human activity recognition based on multisource data from wearable device, 2025 [原始论文](https://doi.org/10.1038/s41598-024-84532-8)；读摘要和检索到的Fig2/8相关原始正文片段，明确讨论上下楼周期的波峰及动作时序，并发现跨人混淆集中于走路、跑步、楼梯。它反驳“把时序运动知识用于区分上下楼”是首次；多设备/阈值/逻辑识别与我们的固定轻量模型同谱时间反向配对干预不同。
7. PLOS ONE 2015 [Feature Selection for Wearable Smartphone-Based Human Activity Recognition with Able bodied, Elderly, and Stroke Patients](https://doi.org/10.1371/journal.pone.0124414)：原始检索正文片段说明跨群体有效的人体位姿、重力和加速度统计特征依赖动作；解释方向可能有价值，但传感器世界坐标、目标人群及采集条件必须独立核验。

## KD与解释的相邻工作
- Nandi et al., Exploring Dimensionality with Knowledge Distillation for Human Activity Recognition, 2025 [原论文](https://link.springer.com/article/10.1007/s44230-025-00112-7)。明确加速度+陀螺仪教师→简化三轴加速度学生；不能称首次。
- 2025 [A tiny inertial transformer for human activity recognition via multimodal knowledge distillation and explainable AI](https://www.nature.com/articles/s41598-025-26297-2)：原始网页检索片段，骨架和惯性时相同步、模态对照已存在；未完整阅读。
- 2024 [Multiscale knowledge distillation with attention based fusion for robust human activity recognition](https://www.nature.com/articles/s41598-024-63195-5)：多尺度语义关系KD、组合传感多种物理信号，已有方法，不以一般多尺度/融合为新颖贡献。
- 2026 [Multimodal Helps Unimodal: Frequency-Aware Distillation for Cross-domain Few-shot Egocentric Action Recognition](https://www.sciencedirect.com/science/article/pii/S1566253526005129)：视频跨域少样本而非IMU HAR，频域/困难样本边界KD概念已出现；未完整阅读。
- InsightPro 436848（arXiv 1610.07031）：50类前臂健身动作，原论文卡片，短重复与组内变异/组间局部相似问题；不能当作楼梯人体证据。
- InsightPro 415826（arXiv 1801.08252）：新参与者少量带标签适配分类头；已有可迁移特征与个体决策差的思路，非无目标标签的跨人结论。

## 检索边界
网页搜索主题包含 walking stair ascent descent biomechanics; sensor HAR confusion phase order; inertial gait time reversal matched spectral statistics; cross-modal phase-aware KD. 未找到精确同时研究原生步态对×物理可观测性×同谱正逆序冻结学生×跨人3/6轴/伪轴配平的论文，但不是穷尽查重。禁止声称首次解释上下楼、首次用gyro、首个跨模态或首个时序归因。
InsightPro的PubMed web-fetch曾返回仅153字符、没有Abstract匹配的不可核验快照（Lin/Weiss/Fadel/Chen），不当作已获取正文；原始摘要由独立公开网页检索验证。Huang的MDPI正文截取成功。原始保存文件见web_*.json。

