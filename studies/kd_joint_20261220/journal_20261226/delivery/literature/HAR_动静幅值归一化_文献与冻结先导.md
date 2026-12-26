# 动静活动的幅值归一化：相关先例及 KU 原 CNN 探索性先导
## 先例和创新边界
KU 是已看过的开发集，以下方案受开发结果启发，不是盲验证：原 CNN LS10 固定600步，raw 相对 shape 的宏F1降低约9.55个百分点，跑步+10.005、下楼+4.937、站立−46.055、坐−26.992、上楼−0.278；加性 RMS 整体仅+0.0457。不得将类别最好的不同模型结果拼接成可实现的总F1。下面文献表表明，“动态/静态分类后分别处理”没有独立新颖性。
- Veltink et al., 1996, *Detection of static and dynamic activities using uniaxial accelerometers*, IEEE Trans Rehabil Eng. https://doi.org/10.1109/86.547939 ：大腿单轴传感器RMS判定动静、按状态识别；证明幅值区分动静是旧先例，并非连续归一化和蒸馏交互。
- Yang et al., 2008, *Using acceleration measurements for activity recognition: An effective learning algorithm for constructing neural classifiers*, Pattern Recognition Letters. https://doi.org/10.1016/j.patrec.2008.08.002 ：预分类与动、静三网络及不同特征。分层分类不能当新贡献。
- Wang et al., 2018, *Towards Human Activity Recognition: A Hierarchical Feature Selection Framework*, Sensors. https://doi.org/10.3390/s18113629 ：分层动静特征选择；并非加速度单输入连续指数。
- Rosati et al., 2018, *Comparison of Different Sets of Features for Human Activity Recognition by Wearable Sensors*, Sensors. https://doi.org/10.3390/s18124189 ：陀螺仪方差用于动静区分，静态依赖加速度均值。不可用学生部署不可见的陀螺仪作为门控输入。
- *Activity Recognition Invariant to Wearable Sensor Unit Orientation Using Differential Rotational Transformations Represented by Quaternions*, Sensors, 2018. https://doi.org/10.3390/s18082725 ：旋转不变与姿势信息的矛盾；不是 RMS 幅值等同于方向信息。
- Straczkiewicz et al., 2021, *A systematic review of smartphone-based human activity recognition methods for health research*, npj Digital Medicine. https://doi.org/10.1038/s41746-021-00514-4 ：背景与验证框架。
- 2024 Scientific Data, *A benchmark for domain adaptation and generalization in smartphone-based human activity recognition*. https://doi.org/10.1038/s41597-024-03951-4 ：不同数据保留的重力背景不同，KU/UCI body acceleration 与 MotionSense total acceleration 应明确区分；同记录 MotionSense body/total 更适合对照，两个不同来源不能当作因果重力实验。
- 2018, *Combining raw and normalized data in multivariate time series classification with dynamic time warping*, J. Intelligent & Fuzzy Systems. https://doi.org/10.3233/JIFS-171393 ：同时用原始与归一数据的前史；raw+shape 双支路本身无新意。
- Ruiz et al., 2021, *The great multivariate time series classification bake off: a review and experimental evaluation of recent algorithmic advances*. https://doi.org/10.1007/s10618-020-00727-3 ：多变量时间序列识别的尺度/水平/形状信息与强基准。
- Xiao et al., 2016, *Movement Prediction Using Accelerometers in a Human Population*, Biometrics. https://doi.org/10.1111/biom.12382 ：以已知站/卧状态做校准；不允许盲外层使用这类目标标签。
- 2025 anonymous *Hierarchical Adaptive Normalization: A Placement-Conditioned Cascade for Robust Wearable Activity Recognition* proposal, https://openreview.net/pdf?id=VONPKc9hae ：与条件归一化相关的匿名预印本，不作为已同行评审的定论。
- Cheng et al., 2020, *Real-time Human Activity Recognition Using Conditionally Parametrized Convolutions on Mobile and Wearable Devices*, https://arxiv.org/abs/2006.03259 ：条件卷积/专家的已有前史。不可把通用软门控本身当作创新。

可证伪的投稿贡献：量化原 CNN 归一化策略在完整多分类混淆中对动态与静态性能的相反影响；分析动态/静态信号幅值保留如何影响 acc→acc+gyro 蒸馏的增量，并用同记录重力对照及新外部人群验证。若门控不超过最强简单臂，不能宣称新性能方法。哪怕 KU LS10 有改善，也没有证明蒸馏收益。UCI 的离散动静路由已由独立代理检验且未胜统一强分层 spline 基线；本先导仅检验不同的连续指数输入变换。

## 冻结六臂公式
每窗原始加速度 a（100×3），r=sqrt(mean(a²))，正且有限。训练折按 person×action 单元等权确定已有 fit_scalars 的 mu=weighted_mean(log r)、sigma=weighted_sd(log r)、s=exp(mu)。z=(log r−mu)/sigma；这是保留原实验的**训练标签分层加权**，并非完全无监督标准化。阈值 z=0、温度1均先验固定；不用动静分类标签拟合阈值，不用外层标签/统计量/ gyro/老师输出。部署只读取当前 acc 窗及冻结 mu/sigma；不得用目标人整批记录、未来窗或目标人标签。各臂使用原预增强 r 与原增强形状 augment(a/r)，因原有轻微重采样并不保证保幅；不能改为增强后 r 以免不同控制协议。对于任一指数 e，输入 x=augment(a/r)*(r/s)^e，测试时去掉 augment：
* shape: e=0；* raw: e=1；* half: e=.5；
* gate: e=sigmoid(z)（高幅值的指数更接近1）；* reverse: e=sigmoid(-z)；
* rms：e=0，并将相同 z 以每类零初始化系数加到末端 logits（v2 既有实现）。
其余五臂 z_head=0，保持同样结构和参数个数。所有臂相同原 CNN 三层卷积/派生 norm+delta/池化、初始化、旋转及时间插值增强流、dropout mask、批次 IDs、样本权重、LS10 (0.9 one-hot+0.1/6)、AdamW 学习率曲线、600 次更新。只使用 KU 已授权开发数据，4固定人折×2既有外层种子9101/9102，CPU单线程独立路径，不读取 UCI test，不改运行中的 MOT 或原桥接代码。无新超参或种子搜索、无 KD 实验。

## 指标、反证与停机
每个外层人/seed/rep 保存原六类别次序 [down,up,walk,run,stand,sit] 的6×6整数混淆矩阵、全类F1、全窗 NLL；审计 manifest 与人员隔离、真类支持及 F1 复算。先检查 shape/raw/rms 与 v2 同折/seed/common600/LS10 的每人六类 F1 和 NLL；报告重放误差与环境版本，如不复现则暂停并排查。最终主指标先按个人宏F1、seed均值，再等权人员均值；报告按人配对的描述区间（折内人重采样，seed作为重复运行）、逐折及类别效应，不把窗作为独立样本。主对比 gate−shape、gate−half、gate−rms、gate−reverse，额外报告 gate−raw，完整数据和结果都报告，不只选跑步。gate若未超过最强非门控 LS 对照的点估计，停止；胜出也仅探索性信号，不后验调阈值，再考虑预注册异源验证。
令 F_G(rep,arm) 为同一完整六类预测混淆中的组 G 类均F1，再对人和种子平均，G_dyn={down,up,walk,run}、G_stat={stand,sit}；跨组错误始终计入原类分母。定义 D=[F_dyn(raw,LS)−F_dyn(shape,LS)]−[F_stat(raw,LS)−F_stat(shape,LS)]，单位百分点。未来若有独立证据需要 KD 分解，定义 I=[F_macro(gate,KD6)−F_macro(gate,KD3)]−[F_macro(shape,KD6)−F_macro(shape,KD3)]；在每折同数据/标签投影/教师容量/预算，同随机流。I 本次不可估计，禁止从仅 LS 实验推断。如未来开发额外可训练门控，训练阈值由嵌套留人训练折确定，使用专家错误监督须源训练交叉拟合，比较相等参数、同样获得 RMS 的非门控交互基线；若用动静标签辅助监督，必须有等监督对照。新数据来源/人群应保持冻结，不因发现失败改变试验。

## 数学与版本说明
书目题名和作者已按 DOI 官方页、PubMed/PMC 核对改正，实验冻结内容不变。指数 sigmoid(z) 单调不代表变换后幅值单调：实际输入乘数为 exp(sigma·z·sigmoid(z))，对 z 求导的符号由 sigmoid(z)[1+z(1−sigmoid(z))] 决定；z<约−1.278 时非单调，极低幅尾重新趋近 shape。reverse 具有对称性质。该形式是压低低幅尾的尺度信号，而非保持原始强度排序，更不是物理强度校准。不据结果重新设计门控。
