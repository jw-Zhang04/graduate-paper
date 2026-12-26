# HAR类级教师方向：直接前史与可发表边界
**当前开发证据（项目给定，非本次复算）**：KU 六轴相对三轴教师类级错类方向跨人余弦0.883；平均转移2.204个百分点，占固定错类总质量8.333个百分点的26.4%，主要在楼梯/走路及站/坐。说明教师的类别关系存在稳定的开发信号，不能直接等同于可由三轴学生利用的知识、陀螺仪因果贡献或泛化性能。

## 最直接六项原始工作（链接均核对）
1. **Zhang et al., 2021, IEEE TIP, Delving Deep Into Label Smoothing** ([DOI](https://doi.org/10.1109/TIP.2021.3089942)，[原文](https://arxiv.org/pdf/2011.12562))。OLS在训练轮内按真实类汇总正确预测的概率向量，下一轮以该类均值软标签监督同类样本（式3–8）。类别级软标签矩阵、类关系平滑与此思想早已存在；本研究差异是不同传感器教师的增量方向、严格跨人估计及定剂量对照，非在线自平滑。
2. **Furlanello et al., 2018, ICML, Born Again Neural Networks** ([PMLR原文](https://proceedings.mlr.press/v80/furlanello18a.html))。CWTM用教师最大置信度加权真标签CE；DKPP固定教师argmax并置乱其他输出，保留单例概率谱和熵但破坏类别对应关系。置乱对照与置信度分离不是新发明；本研究保持真实类质量和类级软化剂量，比较特权传感器增量映射，与其固定教师预测最大类不同。
3. **Zhao et al., 2022, CVPR, Decoupled Knowledge Distillation** ([DOI](https://doi.org/10.1109/CVPR52688.2022.01165)，[原文](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhao_Decoupled_Knowledge_Distillation_CVPR_2022_paper.pdf))。将传统KL拆为目标/非目标两部分，并独立加权。错类相对结构与真类置信区分已有成熟前史；本研究固定两者之一，再对错类方向作同熵反证。
4. **Qian, Le & Harandi, 2025, ICCV, A Good Teacher Adapts Their Knowledge for Distillation** ([原文](https://openaccess.thecvf.com/content/ICCV2025/papers/Qian_A_Good_Teacher_Adapts_Their_Knowledge_for_Distillation_ICCV_2025_paper.pdf))。式5–7以平均教师输出和预测协方差拆分类级相似/类内分布贡献，并单独实证平均项；均值项比类内信息对视觉教师容量更稳健。论文对均值的记法不应强行等同于本研究按真实动作、人分组且固定错类质量的矩阵。类级保留和丢弃样本特异信息亦不是新颖点。
5. **Liu & JaJa, 2021, ICANN, Class-Similarity Based Label Smoothing for Confidence Calibration** ([DOI](https://doi.org/10.1007/978-3-030-86380-7_16)，[原文](https://arxiv.org/abs/2006.14028))。利用特征相似性/语义相似性分配平滑质量；楼梯、走路及动静类别自然相近，故必须同熵比较预设语义矩阵，不能把一般类别结构全算成陀螺仪知识。
6. **Mardanpour et al., 2023, Information Sciences, Human Activity Recognition Based on Multiple Inertial Sensors through Feature-Based Knowledge Distillation Paradigm** ([DOI](https://doi.org/10.1016/j.ins.2023.119073))。REALDISP的加速度、陀螺仪和磁力计三轴教师向减轴或单信号学生传递响应与Tucker特征，并缩小模型。HAR中训练额外惯性模态、部署少传感信号已有明确先例；其9通道及减轴设置不同于本研究固定三轴加速度学生、等容量/预算三/六轴教师的类级增量审计。不可声称首创特权惯性传感器蒸馏。

## 对照为何不可缺
设每个真实类别的错类质量m=0.083333，真类质量1−m，非真类分布v（和为1）；总熵H(q)=h(m)+mH(v)。
- **均匀LS10 U**：同样真类质量及m，检测是否真实方向能胜学生已经很强的常规平滑；固定m时，均匀错类分布具有最大熵，无法同时要求与非均匀U+δ等熵。因此与LS的差异同时涉及熵与结构。
- **同熵错类置乱**：保留真类质量、非真类概率多重集及每类熵，破坏非真类ID与教师方向的对应；比较方向本身，但某一置乱可能偶然保留语义，固定多张置乱（如已有协议）才给出稳健参照。
- **同熵语义平滑**：只使用事先确定的动作关系、等m与按类等H，隔离“任何合理语义结构”的收益；不能用外层混淆调语义。
- **三轴/六轴类均软标签**：用于分辨普通教师关系和新增陀螺信息，并判断差分U+δ是否优于绝对关系；若质量/熵不同须明示，不把差值纯归于模态。教师和学生同人拆分、核对容量、训练样本、预算、随机流；δ仅由源训练人交叉拟合，不能用目标人数据。

## 最窄可主张贡献
如果在预设外层、独立来源上，U+δ同剂量优于LS10、同熵置乱、语义平滑及三轴教师类均控制，且六轴/三轴差分配对稳定，可主张：**对跨传感器HAR中训练期特权陀螺仪的类别级增量关系进行跨人识别与定剂量/熵控制验证，证实部分增量关系可被加速度学生利用。** 这是场景和机制证据，不是首创类级蒸馏/语义LS/置乱；类常数已消除逐窗教师条件信息，不能宣称恢复每窗陀螺仪或证明物理因果。若仅胜置乱却不胜LS或语义，则方向有结构但缺乏实用/传感器特异增益；若都不胜，结论是“可识别的教师类级增量结构不必然可迁移到学生”，保留有价值的负结果及边界。需要独立数据和配对不确定性，不能以余弦0.883或26.4%的剂量占比代替泛化性能。此页只核验文献和论证，无任何新训练。
