# 其他组的训练窗位能否改变两种加速度表示的分差

2026-12-12 聚焦检索公开惯性活动识别论文中的训练窗偏移、传感器异步、验证划分与表示比较，并核对分配设计的来源。以下原文中未找到同时固定目标组训练窗、测试窗和计分集合，只改变其他组训练窗位，再量出两种表示近远分差变化的实验。检索范围有限。

| 原文位置 | 已有先例与边界 |
|---|---|
| [Saha 等，§2.2，第 43 页](https://www.researchgate.net/publication/341055525_Deep_Convolutional_Bidirectional_LSTM_for_Complex_Activity_Recognition_with_Missing_Data) | 训练时扰动窗长并人为错开设备时间戳，用于增强模型耐受性。没有逐目标匹配该组自身的训练位置。 |
| [Kostolani 等，§3.2.3、§3.3、图 5](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2026.1873283/full) | 改变五台传感器间的时差分配，分别扰动训练端、验证端或两端。分配对象是设备，未比较不同七窗组各自选取前后训练窗的影响。 |
| [Saeed Ur Rehman 等，§3.2、图 6](https://www.mdpi.com/1999-4893/17/12/556) | PAMAP2 上，随机森林手工特征相对原始输入的准确率优势随验证方式变化。随机分折与留一人同时改变了目标人是否参训。 |

固定目标自身处理、改变其他单位的分配，在[Hudgens 与 Halloran，§3.3 式 4](https://www.treatment-effects.com/Hudgens-Halloran-2008.pdf#page=5)已有定义。[本次方案](mixed_protocol.md)最贴近这一思路的是**混合模型与按目标窗位重组的旧预测**。直接比较两种训练方案的均值仍混入宏 F1 聚合差异。重组参照拼接了两个模型的预测，分差变化也不必然意味着排名反转。
