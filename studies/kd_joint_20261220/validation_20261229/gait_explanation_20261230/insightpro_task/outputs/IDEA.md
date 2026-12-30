# InsightPro Research Deliverables — Why do inertial HAR models confuse locomotion classes, and which motion cues can transfer from 6 axis to 3 axis students under subject-independent evaluation?

- **Task ID**: `20261230-why-do-inertial-har-models-confuse-022cce`
- **Requested mode**: `native_research` (host enforcement: `unverified_by_core`; knowledge: `api`)
- **Observed actors**: `root` (delegation observed: `True`)
- **Logging enabled**: `True` (evidence generation: 1)
- **Active ideas exported**: 2 (withdrawn: 0)

## 1. 加速度近似的真实跨动作配对：分离旋转特权信息与学生可观测性 (`gait-ambiguity-conditioned-observability`)

- **Version**: v1 | **Verification status**: `verified`

### Problem
传感器缺失使单一设备证据不完整（action-recognition-detection-P0034），跨人分布变化使动作边界不稳定（action-recognition-detection-P0140）。六轴教师更强并不等于3轴学生能学会。当前项目已用自然近对和配平蒸馏，不能把近邻或缺模态作为新发明。

### Mechanism
从 multimodal-alignment-fusion-transfer-I0082 的跨模态可预测性边界和 wearable-lower-limb-assist-control-I0005 的时相条件得到独立洞见：在同人、异真实动作且尽可能异试次的A信号近对，距定义仅源侧A、不使用G或输出。按人内近/非近共同支持比较真正A+G、等维A+ΔA与A+G时间耦合错位；进一步把G的可由源端A预测部分和残差分开，固定目标错类总量，分别探查真实教师独有增益和学生可利用部分。由实测近对难度产生探针分层，不把分层用于外部测试调参、不把多类边界简化为部署二分类。

### Previous Work
- **Differentiating Between Walking and Stair Climbing Using Raw Accelerometry Data** — https://pubmed.ncbi.nlm.nih.gov/32863979/ [abstract; PubMed abstract; 32 subjects, Fourier and wavelet features]
  - Overlap: 已提出利用原始加速度频谱区分平地、上楼、下楼。
  - Difference: 以下候选不是再提出频谱分类，而是在保留频谱不变时间序作对照，并区分动作配对和模型多类响应。
- **Smartphone-Based Activity Recognition Using Multistream Movelets Combining Accelerometer and Gyroscope Data** — https://www.mdpi.com/1424-8220/22/7/2618 [excerpt; Methods/Results和slow walking片段，4人个人模板]
  - Overlap: 联合传感与短窗模板可减少部分步态误判，慢走易混淆。
  - Difference: 当前目标是跨人固定模型的证据边界，而不是个性化模板精度。
- **Determining motions with an IMU during level walking and slope and stair walking** — https://pubmed.ncbi.nlm.nih.gov/31623527/ [abstract; 原始PubMed摘要，30人鞋上固定IMU]
  - Overlap: 基于步态时相的角速度与联合传感识别已知。
  - Difference: 设备体位不同，不推断真实足跟/足趾事件；比较动作对的加速度可观测性和真角速度相对等维伪轴贡献。
- **Exploring Dimensionality with Knowledge Distillation for Human Activity Recognition** — https://link.springer.com/article/10.1007/s44230-025-00112-7 [excerpt; 原始文章第3节检索片段]
  - Overlap: 6轴教师到3轴学生已存在。
  - Difference: 按实际动作对和源侧A可观测性做真实/伪轴等维、相位错配和近/非近差中差。

### Novelty Check
- **Already-done test**: 不能将步态错分、频谱分类、步态相位特征、双流联合识别或六轴到三轴KD当新颖性。此前本项目也做过权重、同人排序、近对和P/M/S错类干预。
- **Remaining contribution**: 现有自然近对工作使用多类P3/P6、旧WISDM真实gyro身份有限；此处只检验明确的增量：原生动作对×真G/等维ΔA×实际A近/远×相位控制，并在通过后独立检验A可预测投影。
- **Unresolved risks**: ["反序属于数字干预且可能OOD，不是物理可逆", "跨库采集条件不同、无关节数据", "四库已用于开发", "PubMed原文抓取受限，若干来源仅摘要"]

### Experiment / Validation Plan
锁定训练源内距离、近远分组及共同支持规则，确保人员和录制分块；以同人二类平衡准确率与成对分数排序，真−伪的近远交互为检验，记录其他模型最终多类表现、参与者区间。只有真G相对伪G在难对中有稳定增量才进一步检验从A预测特权信息的可观测性。需要独立队列复验；若WISDM只有合并楼梯不能推断上下方向。

### Failure Conditions
真实G未胜过等维差分，或真−伪的近远交互不稳定，即否定近对中的特权补偿假设；若真实G有增量但三轴源侧不能从A预测G的有用成分，也不应直接蒸馏。不同库方向反转不容许宣称通用机制。

### Scientific Potential
最有机会连接XAI和算法但风险高；本轮只做源侧可证伪探索，后续需真正独立验证与固定预算学生实验。

## 2. 用同谱时间方向和跨动作反证拆解步态混淆 (`gait-temporal-decision-failure`)

- **Version**: v1 | **Verification status**: `verified`

### Problem
源侧步态混淆不能从普通准确率、加速度频谱重叠或人体动作差异直接归因到模型。InsightPro action-recognition-detection-P0106 说明短序列共享局部模式与执行差异问题；action-recognition-detection-P0140 说明跨用户分布偏移；公开步态研究已证实方向与周期差异，当前目标是区分生理信号线索和模型决策捷径，不主张问题完全无人解决。

### Mechanism
受 wearable-lower-limb-assist-control-I0005 的步态阶段线索启发（真实外骨骼接触事件，不等于设备手机事件）。对真实x施加循环起点移位C_s及同起点逆序T，正逆序保留逐轴样本分布与功率谱；测全类转移D_{y,k}=P(f(T C_s x)=k|y)-P(f(C_s x)=k|y)，把真平走/跑步和静坐站立作为关键负对照。若多个不同真实步态在逆序后集中同一类，该响应不能解释为相反物理动作。将实际传感器概念探针、同人和跨人排序、全类头决策的可分性分开；不要以反序强制训练标签。初步开发验证已发现MOT上楼/平走均偏向下楼，仍需独立复验。

### Previous Work
- **Differentiating Between Walking and Stair Climbing Using Raw Accelerometry Data** — https://pubmed.ncbi.nlm.nih.gov/32863979/ [abstract; PubMed abstract; 32 subjects, Fourier and wavelet features]
  - Overlap: 已提出利用原始加速度频谱区分平地、上楼、下楼。
  - Difference: 以下候选不是再提出频谱分类，而是在保留频谱不变时间序作对照，并区分动作配对和模型多类响应。
- **Logical reasoning for human activity recognition based on multisource data from wearable device** — https://doi.org/10.1038/s41598-024-84532-8 [excerpt; 原始论文检索正文中 Fig.2/8 相关段落与PubMed摘要]
  - Overlap: 已经利用上下楼周期波峰/时序逻辑，并记录跨人步态错分。
  - Difference: 多设备/逻辑规则不是冻结学生的同谱反序反证；用平走、静态等负对照识别共用时间方向捷径。
- **Smartphone-Based Activity Recognition Using Multistream Movelets Combining Accelerometer and Gyroscope Data** — https://www.mdpi.com/1424-8220/22/7/2618 [excerpt; Methods/Results和slow walking片段，4人个人模板]
  - Overlap: 联合传感与短窗模板可减少部分步态误判，慢走易混淆。
  - Difference: 当前目标是跨人固定模型的证据边界，而不是个性化模板精度。
- **Determining motions with an IMU during level walking and slope and stair walking** — https://pubmed.ncbi.nlm.nih.gov/31623527/ [abstract; 原始PubMed摘要，30人鞋上固定IMU]
  - Overlap: 基于步态时相的角速度与联合传感识别已知。
  - Difference: 设备体位不同，不推断真实足跟/足趾事件；比较动作对的加速度可观测性和真角速度相对等维伪轴贡献。

### Novelty Check
- **Already-done test**: 不能将步态错分、频谱分类、步态相位特征、双流联合识别或六轴到三轴KD当新颖性。此前本项目也做过权重、同人排序、近对和P/M/S错类干预。
- **Remaining contribution**: 需用独立新队列和具有真实运动标记的条件复验；当前可提出的差异是同谱反序、配对候选、真实多类第三类流向及特权信息可观测性的组合诊断。尚未进行穷尽查重。
- **Unresolved risks**: ["反序属于数字干预且可能OOD，不是物理可逆", "跨库采集条件不同、无关节数据", "四库已用于开发", "PubMed原文抓取受限，若干来源仅摘要"]

### Experiment / Validation Plan
预先固定各原生动作对及所有真实动作。留人独立模型和更长原始试次，正反时序×多个起点配对；对照不改变起点、同谱逆序、局部时间块重排及静态/跑步，记录振幅谱一致、真实全类流向、二类排序、第三类以及模型头可读性。采用真实步速/步态事件或独立运动捕捉验证信号与人体运动关系。若可使用独立人群冻结，不以h0或已开发源再次充当独立复验。

### Failure Conditions
若相位/端点或派生特征对齐解释全部效应，或不同模型/新参与者完全不复现，放弃共用时间方向捷径假设；若静态也普遍被推向下楼，则更像通用OOD偏置；若真实传感器读数与人体事件无对应，不能进行人体归因。

### Scientific Potential
较高的可证伪机制问题，初步结果强但只能证明固定模型对数字时间方向敏感，不支持倒放等于现实下楼。需要独立人群与模型复现。
