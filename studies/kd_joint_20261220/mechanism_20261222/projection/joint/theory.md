# 哪些约束使两步投影必要

[实测结果](README.md) · [基础定义](../math.md) · [J 的实现](joint.py) · [O 的实现](ordinal/ordered.py) · [独立数值核对](check.py)

## 一个优化问题，三种信息要求

先只看一个训练人做一个动作的全部增强呈现。权重 $a_i>0$ 由真实批次内的损失系数在此组再归一化，$\sum_i a_i=1$。$K$ 个类别中把真实动作放在首列。教师、软目标及最后训练标签分别记为

$$
E_i=(1-m_i,m_i r_i),\quad Q_i=(1-s_i,s_i v_i),\quad
T_i=(1-\lambda)e_y+\lambda Q_i.
$$

$m_i$ 大表示教师留给其他动作的总量大。本文把这个判断简称为教师的难度判断，不假定它能反映客观难度。所有教师概率均正。设 $u$ 为 $K-1$ 个非真类上的均匀分布，$b=\epsilon(K-1)/(\lambda K)$，本次 $\epsilon=0.1,\lambda=0.5$。三种方法使用同一个可行集作为起点

$$
\mathcal F=\left\{Q_i\in\Delta^{K-1}:\ \sum_i a_i Q_i=(1-b,bu)\right\}.
$$

因此每组 $T$ 的均值恰是 LS10，且每一行的真类概率大于一半。最小化的量始终是**混入硬标签前**的加权 KL

$$
D(Q\Vert E)=\sum_i a_i D_{\rm KL}(Q_i\Vert E_i)
=\underbrace{\sum_i a_i D_{\rm Ber}(s_i\Vert m_i)}_{A(Q)}
+\underbrace{\sum_i a_i s_i D_{\rm KL}(v_i\Vert r_i)}_{B(Q)} .
$$

| 解 | 在 $\mathcal F$ 上追加的要求 | 可改变的量 |
|---|---|---|
| J | 无 | 总量次序和间距均可改变 |
| O | $m_i\le m_l\Rightarrow s_i\le s_l$ | 相邻等级可以合并，相同原总量必须相同 |
| P2 | $\operatorname{logit}s_i-\operatorname{logit}m_i$ 为组常数 | 总量赔率只能整体乘同一个数 |

这里的 O 是保序投影。J 和 O 的可行集是闭凸集。P2 的等式看似非线性，但均值条件唯一确定常数 $c$，因为 $\sum_i a_i\sigma(\operatorname{logit}m_i+c)$ 从 0 严格递增到 1。于是 P2 只增加了固定各行 $s_i$ 的线性约束。三者均有正的可行点，取相应的总量配均匀条件分布即可。紧性和严格凸性给出存在性与唯一性。若解含零分量，沿线段稍移向正可行点，零分量的 KL 单侧导数为负无穷，故解为正。

**P2 的全局最优性。** 第一阶段的二元 KL 极小解正是上面的 $s_i$，在此解处 $A$ 固定，第二阶段最小化 $B$ 就在相应可行集上全局最小化 $D$。等价地，先在 $\mathcal F$ 上把 $A$ 降到可能的最小值，再在所有取得该最小值的目标中取唯一最小 $D$。若同时要求保留非真类两两对数比的跨窗差，则连第二阶段的自由度也已用尽。详见[最大不变量证明](../math.md)。所以在这些条件都不变时，换求解器不能产生另一套更优的精确标签。

上述性质针对 $Q$。最终的非真类总量是 $\lambda s_i$，其排序不变，普通对数赔率差一般缩小。若看带上限的赔率 $\lambda s_i/(\lambda-\lambda s_i)$，则仍等于 $s_i/(1-s_i)$。全组均值约束也没有保证每一步参数更新中的人员效应为零。

## J 与 P2 何时给出同一个解

记 $\ell_i=\operatorname{logit}m_i$。对各非真类的均值加乘子 $d_j$，用真类列作为零基准，令

$$
Z_i(d)=\sum_j r_{ij}\exp d_j,\qquad
v_{ij}(d)=r_{ij}\exp d_j/Z_i(d).
$$

取拉格朗日函数 $D-d^\top(\sum_i a_i s_i v_i-bu)$。先固定 $s$ 极小化各行条件分布，得到上式。剩余部分为

$$
\sum_i a_i \{ D_{\rm Ber}(s_i\Vert m_i)-s_i\log Z_i(d)\}+b\,d^\top u.
$$

J 给出 $\operatorname{logit}s^J_i=\ell_i+\log Z_i(d^J)$。列乘子由 $\sum_i a_i s^J_i v_i(d^J)=bu$ 确定。这等价于对完整的 $K$ 列做加权行列缩放。J 保留所有类别对的跨窗对数比差，包含真类与某个特定错类的对比。把错类合成一个总量时，归一化因子 $Z_i$ 却会随每窗的混淆结构变化。

**充要条件一**　$J=P2$ 当且仅当 $Z_i(d^J)$ 在组内为常数。必要性由总量对数赔率式直接得到。充分性来自 J 此时已满足 P2 的额外约束，在较小的可行集上仍是唯一最优解。等价地，向量 $\exp d^J$ 与所有 $r_i-r_l$ 正交。若这些差张成和为零的整个子空间，必须是各非真类乘子相同。若教师各窗的 $r_i$ 恰好相同，则无论列乘子如何都等价。

**充要条件二**　$J=O$ 当且仅当 $\ell_i+\log Z_i(d^J)$ 对原 $\ell_i$ 单调不降，且同值保持相同。对于 $\ell_i<\ell_l$，发生严格倒序恰好需要

$$
\log Z_i(d^J)-\log Z_l(d^J)>\ell_l-\ell_i.
$$

只要 J 发生倒序或打破原平局，就必须增加某种约束才可保序。此时 O 是最小代价的选择。严格要求不同总量永不合并会形成开约束，最小值可能取不到，故 O 采用弱序。

**例子。** 同一人同一真实动作，两个等权三类教师输出为 $(0.60,0.39,0.01)$ 和 $(0.61,0.20,0.19)$。原非真类总量 $0.40>0.39$。J 将两者改为约 $0.09831<0.16836$。O 都改为 $0.13333$。P2 保留严格的先后及精确的对数赔率差。若两窗的非真类比例都为 $3:1$，三种解重合。两种情形均可由 [check.py](check.py) 复核。

## 保序解 O 如何计算

上面的条件分配公式对 O 仍然成立。对固定 $d$ 只需校正 $x_i=\ell_i+\log Z_i(d)$。按 $m_i$ 从小到大排序，先把相同 $m_i$ 的 $x_i$ 按权重合并。若相邻块左边均值高于右边，合并这两个块并重算加权均值，直到不再下降。设最终块为 $H$，$a_H=\sum_{i\in H}a_i$，则

$$
s_i^O=\sigma\left(\frac{\sum_{l\in H} a_l x_l}{a_H}\right),\quad i\in H .
$$

先平均**对数赔率**，再取 sigmoid。理由是每行对 $s_i$ 的导数为 $a_i(\operatorname{logit}s_i-x_i)$，共用总量的块对其求和为零。合并相邻违序块给出的累积残差 $\sum_{i\le l}a_i(x_i-\operatorname{logit}s_i)$ 在不同原等级的边界非负，在拟合等级严格上升处为零，末端为零。这正是单调约束的非负乘子和互补条件。严格凸性保证该解全局最优。

最后对 $d$ 解 $R(d)=\sum_i a_i s_i v_i-bu=0$。在分块固定处，记 $\bar v_H=\sum_{i\in H}a_i v_i/a_H$，则

$$
\nabla R(d)=
\sum_i a_i s_i\left[\operatorname{diag}(v_i)-v_i v_i^\top\right]
+\sum_H a_H s_H(1-s_H)\bar v_H\bar v_H^\top .
$$

第一项仅在常数方向为零，第二项在该方向为正。使用 J 的对数列乘子初始化，在分块改变处重新计算。代码不依赖求根器的成功标志，每组检查列残差、行合法性、保序、累积乘子与互补性。[小规模独立检查](check.py)还直接在概率坐标中使用 SLSQP 求解，比较有倒序、同值、权重不等、单行及三解重合的情况。

## 精确衡量额外代价

以下等式均在同一权重下成立。把行权重乘到联合分布 $a_iQ_{ij}$ 上，行和与列和都是线性等式。对 J，$\log(J_{ij}/E_{ij})$ 是行常数加列常数，与任意满足相同边际的 $Q-J$ 内积为零。于是

$$
D(Q\Vert E)=D(J\Vert E)+D(Q\Vert J).
$$

同理，令 $A_Q=A(Q)$，$B_Q=B(Q)$，$s^2$ 指 P2 的总量向量，$D_b$ 为按 $a_i$ 加权的逐窗二元 KL，则

$$
A_J-A_{P2}=D_b(s^J\Vert s^2),\qquad
B_{P2}-B_J=D(P2\Vert J)+D_b(s^J\Vert s^2).
$$

J 必然在保持教师条件混淆上至少与 P2 一样接近，P2 必然在保持教师二元总量上至少与 J 一样接近。若 J 和 P2 不同，两式右侧均严格为正。前一个结论指 $s_i$ 加权后的条件 KL，不能改成逐窗无权比较。此处 $P2$ 均指软目标。

把 O 插入可行集之间，按同一目标函数得到

$$
\begin{aligned}
D(P2\Vert E)-D(J\Vert E)
&=\underbrace{D(O\Vert E)-D(J\Vert E)}_{\text{保序所需的最小代价}}\\
&\quad+\underbrace{D(P2\Vert E)-D(O\Vert E)}_{\text{再保留精确间距的代价}} .
\end{aligned}
$$

第一项恰为 $D(O\Vert J)$。第二项**至少**为 $D(P2\Vert O)$，因为 O 含不等式约束，对任何可行方向的一阶内积非负，未必等于零。若所有原始总量都不同且 $J\ne P2$，第二项严格为正。否则 P2 也是 O，P2 严格保序使全部序约束不活跃，必与 J 重合，矛盾。存在原始平局时需保留同值等式，不能直接沿用这个论证。

**什么条件使 P2 必要。** 若只想对齐均值，J 已足够。若还要求不颠倒、不拆散平局，O 已足够。若要求精确保持每一对二元对数赔率差，并希望整体 KL 尽可能小，唯一解就是 P2。唯一性约束的是输出，计算时不一定要按两个独立程序执行。三者均未直接优化学生留人宏 F1。

## 数学来源与工作边界

[Csiszár 与 Shields，定理 3.2](https://www.renyi.hu/~csiszar/Publications/Information_Theory_and_Statistics%3A_A_Tutorial.pdf#page=30)给出线性族信息投影的勾股恒等式。[FairProjection，式 1–2](https://proceedings.neurips.cc/paper_files/paper/2022/file/fd5013ea0c3f96931dec77174eaf9d80-Paper-Conference.pdf#page=4)在群体平均约束下最小化预测分布改动。[Jordan 等](https://arxiv.org/pdf/1904.04761#page=2)讨论保序回归与相邻违序合并。[Lim 等](https://proceedings.mlr.press/v162/lim22b/lim22b.pdf)也已在最优传输计划上施加次序约束。这里把次序放在按损失权重配平的教师总量上，用跨人员训练目标的结构推导三种解之间的分界和代价，再检验这些分界是否影响学生识别。上述通用数学工具均有先例。
