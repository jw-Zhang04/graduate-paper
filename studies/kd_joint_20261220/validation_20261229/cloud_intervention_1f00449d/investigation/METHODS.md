# 可直接复跑的数学与工程说明

## 1　研究范围

沿用 [jw-Zhang04/graduate-paper 1f00449d](https://github.com/jw-Zhang04/graduate-paper/tree/1f00449d249871ac436400f0b7d538d8f7fd22f2/studies/kd_joint_20261220/validation_20261229) 的骨干、教师特征、人员划分和双传感器训练清单。每库的源端 1/2/3 折轮换。只使用各次训练人员构造监督，验证时 CNN 输入只来自加速度。协议与更正见 protocol.md。所有分析均属开发研究。GITHUB 的六项原实验已在本地做过，本包不声称复现整个原实验。新实验无 S3/S6 训练臂，P 和 M 的实现也须按本包解释。通过人工构造的一对近邻矩阵单独检验类别分配效应。训练过程中额外加入的解释检查单列，未经独立确认。

## 2　严格配平的两臂指向哪个统计量

设 R 为训练折六轴输出汇总的条件错类分布，π 为实际训练流行权重。本次每个训练人员包含所有动作，人和动作等权使得 π 均匀。选择互异动作 i,j,a,b，要求 i 行首选 a 且相对 b 领先至少 0.01，j 行更偏向 b。求公共中心 C 使得行和为一、非负、对角为零、πᵀC=πᵀR，并在 i 和 j 两行分别把 a、b 置为相同值。线性规划和枚举选择到 R 的加权逐行 TV 最小的可行中心，另约束正负臂首二差、行权重和非负性。取

    D = δ diag(π)⁻¹(e_i−e_j)(e_a−e_b)ᵀ
    T± = (1−B)I + B(C ± D)
    B = 0.1(1−1/K), δ = 0.01251

P、M 为真实教师先验衍生，正负臂为人工干预。正臂在 π 加权平方距离上更接近 R。它和负臂的错类概率逐行只交换两项，保持彼此的行熵、行峰值、全体排序后的行元素、真类概率和原教师列边际，条件分布加权 TV 为 4δ，完整监督 TV 为 4Bδ。**C 与 R 的距离不一定小，尤其 WISDM。两个人工矩阵的行熵彼此匹配，未要求和 R 相同。** 两臂差不能直接当作使用六轴教师的实际收益。

固定同一预测函数及同一批加权输入，m(x)=z_a(x)−z_b(x)，H=E[m|y=i]−E[m|y=j]。由交叉熵对标签的线性和 softmax 对数归一项抵消，得到

    L₊(θ)=L_C(θ)−BδH(θ)
    L₋(θ)=L_C(θ)+BδH(θ)
    L₋(θ)−L₊(θ)=2BδH(θ)

加同一个正则项仍成立。期望使用相同 π 下的条件权重。若同一可行集合中两个目标均达到全局最优，将 L₊(θ₊)≤L₊(θ₋) 与 L₋(θ₋)≤L₋(θ₊) 相加，得到 H(θ₊)≥H(θ₋)。若全局目标间隙分别至多 ε₊,ε₋，下界变为 −(ε₊+ε₋)/(2Bδ)。这里只涉及训练目标，没有证明 CNN 全局收敛，也没有推出留人上的不等式。实际批次内 π 可变，不对每步 SGD 单独作此保证。

对冻结特征 h，若 z=Wh+b，同一 θ 下 L₋−L₊ 对 b 的梯度为零，对 W 的梯度恰为 2Bδ(e_a−e_b)(μ_i−μ_j)ᵀ，其中 μ 是加权类内特征均值。其秩至多一。共享特征固定也有渠道产生可见的响应。它没有声称最后训练出的权重差仍为秩一。

一个无需拟合即可得到的反例为给定真实标签的理想目标输出 T±。本试验真类质量超过 0.9，因此两臂对该标签的 argmax 均正确，H 仍然可以不同。这个构造只说明逻辑可能性。shadow.py 另实现了完全不读取真标签的反例。

## 3　如何判断响应是否有识别价值

1. 给定每个验证人，错类读出 AUC 为随机取 i 类窗和 j 类窗，前者 z_a−z_b 高于后者的比例，同分记一半。按人计算 Mann–Whitney 秩统计量。每人统一的正温度或固定偏置都保持同一模型的该 AUC。它与真正 i/j 间隔 z_i−z_j 的 AUC 含义不同。原动作对可能容易区分，应同时报告后者的天花板。
2. shadow.py 固定同种子的 P6 预测。仅当第一名为 i 或 j 时，分别在两个副本中按相反规则排列 a,b 的分数。它们始终是非第一名，所有窗口的第一名和分数多重集不变，逐窗熵、最高分和宏 F1 均不变。此反例不保证 NLL、Top-2 或真实训练动力学相同。它用于证伪“错类读出必然意味着识别改善”。
3. 令 d=m₊−m₋，分别对 P6、P3 的预测类别做条件均值查表。readout_decomp.csv 的 between/within 为同人诊断的精确分解，cross_pred 和 cross_resid 是在该折其他验证人的预测类别上估计查表值后应用于本人的分解，缺失类别回退到其他人整体均值。查表仅是解释分析，未用于预测真实动作或选择模型。disagreement 里只在有观察值的组内概括，不比较稀疏组的绝对高低。
4. frozen.py 对冻结的 P3（只接受三轴教师监督）特征，仅用训练人原始窗拟合两份线性 softmax 头。按训练权重中心化和标准化，正则为 0.001/2 倍含截距的平方范数，用 L-BFGS-B 分别求解，目标残差上界为 ‖∇L‖²/0.002。训练流、特征、目标和正则在两头之间配平。它是检验机制是否需要更新骨干的充分性对照，不能把两套训练产生的差值相减当作中介因果效应。
5. probe.py 对每份冻结编码器重新拟合同一真标签岭回归头。用训练人中心化，惩罚为平均协方差特征值的 0.1 倍，同时报告 0.01 和 1。测试输出记为 F。由于算子对训练目标线性，标签改为 YT 后分数恰为 FT。岭回归输出未必是概率。交叉两份特征与两份目标，给出更换顺序平均后的边际差及交互。只在探针模型内解释此分解。
6. certify.py 对旧固定偏置反例给出两项加强。对每人每真类，若原第一名 c 严格变为 d，任何固定类别偏置与正缩放均要求 b_d>b_c。枚举至多 6! 个偏置顺序，最少违反边数提供包含长度大于二环的第一名失败下界。对每个错类对，固定偏置将原 logit 差阈值平移。按原差排序扫描所有切点，最少方向错误数是允许每个错类对独立阈值后的宽松下界。对目标平局不计错，原差同分允许在有序并列块内切分。全局偏置应同时满足所有约束，故这些下界仍保守。第一名下界以窗口为分母，错类顺序下界以窗口×错类对为分母。同一臂跨种子用于描述自然波动，并非同噪声的随机化检验。
7. flow.py 在同一人、设备、动作对中，按照 RMS 归一加速度距离贪心一对一配对，走路与各楼梯动作、坐与站。距离及角速度对数 RMS 之差的高低阈值取其余训练人员的中位数再取中位数。允许窗口用于不同动作对。C 为全类正确，D 为指定对手分数超过真类（不要求它排名第一），O 为胜过该对手但输给其他类。代码检查没有二选一同分。把旧状态到新状态的正向流减逆向流记作净流，则二类收益=净 D→C + 净 D→O，完整收益=净 D→C + 净 O→C。第三类损失变化为两者之差。I=(M6−P6)−(M3−P3)，不能解读成去除了所有先验差异的净陀螺仪效应。高低角速度差比较仅纳入同人同动作对内的共同支持，不作因果解释。使用的是全新双传感器窗口，未把旧 WISDM 评价行号当作配对键。

## 4　复现

在仓库根目录将压缩包中的 investigation 放好，原始数据置于 data。可用 HAR_REPO 和 HAR_DATA 指向其他位置。Python 3.12，NumPy 2.3.5，Pandas 2.2.3，SciPy 1.17.0，scikit-learn 1.8.0，Torch 2.7.1 CPU。运行下列命令时，train.py、probe.py、frozen.py 会复用脚本旁已有的结果。完整重训请将脚本复制到空白的独立目录再运行。只读已保存的指标和预测无需重训。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python investigation/prepare.py
python investigation/train.py
python investigation/readout.py
python investigation/shadow.py
python investigation/certify.py
python investigation/frozen.py
python investigation/probe.py
python investigation/flow.py
python investigation/checks.py
```

results/runs 下每折一个先验与索引包、矩阵核查表和各臂训练权重、logits、损失曲线。折内评估行对应原 train 清单中的 eval_idx，顺序与 y、subject 一致。probe 和 frozen 保留全部新增探针输出。训练时间以程序实际日志为准。不打包原始传感器数据。镜像矩阵使用 mirror.py 中的 fit 函数，单独执行该文件是历史方案入口，本轮仅需运行 train.py。

## 5　与文献的关系

- Jiaxi Tang, Rakesh Shivanna, Zhe Zhao, Dong Lin, Anima Singh, Ed H. Chi, Sagar Jain (2020，2021 修订). [Understanding and Improving Knowledge Distillation](https://arxiv.org/pdf/2002.03532). arXiv:2002.03532。已有类别关系及实例难度解释。本轮贡献候选是配平后的方向性检验及反证。
- Stefan Wolf, Dennis Loran, Jürgen Beyerer (2024). [Knowledge-Distillation-Based Label Smoothing for Fine-Grained Open-Set Vehicle Recognition](https://openaccess.thecvf.com/content/WACV2024W/RWS/papers/Wolf_Knowledge-Distillation-Based_Label_Smoothing_for_Fine-Grained_Open-Set_Vehicle_Recognition_WACVW_2024_paper.pdf). IEEE/CVF WACV Workshops。教师混淆先验已有相关工作。
- Christodoulos Kechris, Jonathan Dan, David Atienza (2026). [Time series saliency maps: Explaining models across multiple domains](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kechris26a/kechris26a.pdf). ICML, PMLR 306, 56628–56649。跨域归因的完整性与扰动有效性需分开检查。
- Dennis Wei, Inkit Padhi, Soumya Ghosh, Amit Dhurandhar, Karthikeyan Natesan Ramamurthy, Maria Chang (2025). [Final-Model-Only Data Attribution with a Unifying View of Gradient-Based Methods](https://proceedings.neurips.cc/paper_files/paper/2025/file/99d7326032bbed26de1b244beaff6a84-Paper-Conference.pdf). NeurIPS 38。最终模型的训练数据敏感性与实际训练历史须区分。
- Min Wu, Haoze Wu, Clark Barrett (2023). [VeriX: Towards Verified Explainability of Deep Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2023/file/46907c2ff9fafd618095161d76461842-Paper-Conference.pdf). NeurIPS 36。形式解释取决于允许变化的集合，不能直接推出真实运动因果。

本轮方案是独立推导的诊断设计，未穷尽近邻文献，未主张首创。数据源及原作者信息见 [datasets-v2](https://github.com/jw-Zhang04/graduate-paper/releases/tag/datasets-v2)、[datasets-v1](https://github.com/jw-Zhang04/graduate-paper/releases/tag/datasets-v1)，其中 AICOS 为腿部手机候选子集，非完整数据库。

完成 checks.py 后执行以下附加汇总。gyro_permutation.py 在有共同支持的近距同人同动作对内打乱高低角速度差标记，保持标记计数、配对与训练结果。destinations.py 将 O 的净增量细分为来自 C 和 D、原第一名是否相同。只在 M3 与 M6 间作此分解。summary.py 输出主表、稳定性、冻结头区间和覆盖规模。

```bash
python investigation/gyro_permutation.py
python investigation/destinations.py
python investigation/summary.py
```
