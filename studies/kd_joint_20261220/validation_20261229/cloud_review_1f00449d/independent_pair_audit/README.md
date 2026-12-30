# 原始 logits 的竞争状态与概率分账：独立复算（2026-12-30）

## 数据及合同
从既有配对包 `HAR_natural_boundary_20261230_complete.zip`（Library libfile_af4d558e616c81918b75592c70574d90，SHA256 ef3d46ada02f69fb4db76f640684f7be624a8cb63c4cda2ce14551463a8604e9）读取冻结配对和原分数；从本地 archives/HAR_20261230/dot/{07_pms_supervision,17_pms_remaining_libraries} 读取 168 个已训练 25K 端点。按 native_eval_row/person/y/paired_row 及 COMPLETE 哈希核对，原 48,463 多规则配对中取 11,638 异类近邻对、两种子、七臂，两端共 325,864 条重放记录，margin 记录差最大 4.77e−9，无指定类对精确同分。主三库 close 为 62 人 5,279 对；KU另列。所有结果是同一旧模型的事后诊断，不训练、不打开 h0，不能以窗口或配对数扩大独立样本数。先按人/类对/种子/两端等权平均，再人、库等权，10,000 次人级成对抽样，库间独立随机流；描述区间未经多重比较校正。

## 预先定义的三状态与精确分解
C=全多类正确，R=未胜指定竞争类（不一定实际 top1 是该类），O=胜指定竞争类但被其他类别超过。ΔA2=ΔC+ΔO，ΔAK=ΔC=ΔA2−ΔO。由真实类 y 和固定另端竞争类 r，可直接算 raw NLL=logsumexp(z)−z_y，二类条件 NLL2=logaddexp(0,z_r−z_y)，余类损失 NLL_other=NLL−NLL2；同一原窗该余项非负。不是因果中介。未重新拟温。主交互 I=(M6−P6)−(M3−P3)。

| 主三库 close | ΔA2 (pp) | ΔAK (pp) | ΔO (pp) |
|---|---:|---:|---:|
| M6−P6 | +.832 [−.016,+1.804] | +.627 [−.379,+1.738] | +.206 [−.745,+1.195] |
| M3−P3 | −.016 [−1.529,+1.510] | +1.057 [−.211,+2.540] | −1.073 [−2.398,+.100] |
| I | +.849 [−.853,+2.703] | −.430 [−2.143,+1.060] | +1.279 [+.192,+2.490] |
| S6−M6 | −1.041 [−1.982,−.200] | −1.517 [−2.861,−.382] | +.476 [−.718,+1.769] |

I 的 ΔO 在 AICOS/MOT/WISDM 为 +2.604/+.470/+.762，22人增、17减、23平（容差1e−10 pp）。仅主三库均值的描述区间为正；各库区间跨零；去掉 AICOS 后另两库等权 +.616 [−.208,+1.703]；逐人留一总均值仍为正。I 的 A2 并非三库均升：AICOS +2.902，MOT −.401，WISDM +.045。close 减非close在共同人×类对×种子支持的56人上，I 的 ΔO 差 +3.531 [+.644,+7.565]，但 AICOS +9.264、MOT +.733、WISDM +.595；去 AICOS 后 +.664 [−.390,+1.977]，集中于 AICOS。其A2差 +1.551 [−1.225,+4.246]、AK差−1.979 [−5.593,+1.499]，不支持全局近距特异分类损伤结论。

I 的 ΔO=Δ(C→O)+Δ(R→O)−Δ(O→C)−Δ(O→R)；四项交互净贡献分别 +.136、+.274、+.473、+.395 pp，表明不仅是更多局部改善落入余类，也包括较少释放余类错误（后两项约合 .868 pp）。R→O 增量区间跨零；不要把全部1.279归为新产生的R→O。M6−P6本身新增C→O 1.078、R→O .792、释放O→C 1.048、O→R .616，净+.206。I 不是纯替换传感器信号的因果效应。

### 概率对照（raw NLL，自然对数）
M6−P6：NLL2−.004099，余项−.002672，总−.006771，均跨0。M3−P3：NLL2+.001229、余项−.008829、总−.007600。I：NLL2−.005328 [−.027824,+.015044]，余项+.006158 [−.002507,+.015275]，总+.000829 [−.021616,+.022221]。有方向抵消，但尚不能说概率竞争效应确立。作为参照，M6−LS10 NLL2−.03158 [−.06285,−.00274]、余项−.05293 [−.07017,−.03624]、总−.08451；同时 A2与AK描述区间跨0。这并非六轴独有，因为参照不是结构相同的三轴教师。S6−M6的raw NLL总差+.01374区间跨零。

### 与历史、基线和文献的独立交叉核对
旧 MOT/UCI 41 人桥接交叉替换的直接质量源平均边际与此 I 不同。另一次独立原 logits 核对覆盖339,216配对臂种子记录，精确同分0；MOT 净ΔO−.151 [−.476,+.138]，UCI +.232 [0,+.675] pp。UCI C→O+.1174，O→C=0，R→O+.1225，O→R+.0077；两条路径近似等量。MOT C→O .5612、O→C .5897、R→O .3252、O→R .4481；方向相反。两库的二类收益均由第一旧种子负→第二正。不是独立外验。跨容量的6.8K Prior6−25K KD平均+.181 pp，库内双尾10%修剪后−.175；同宽 Prior6−LowKD原+.799、修剪仍+.635。暂不声称非劣或容量因果。

## 文献的区别
- [Allwein et al., JMLR 2000](https://www.jmlr.org/papers/v1/allwein00a.html) 及 [Hastie/Tibshirani, NeurIPS 1997](https://papers.nips.cc/paper_files/paper/1997/hash/70feb62b69f16e0238f741fab228fec2-Abstract.html)：二类与多类耦合已有研究；本实验分析同一个多类模型的自然真实动作窗。分解恒等式并非新定理。
- [Zhao et al., CVPR 2022 DKD](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhao_Decoupled_Knowledge_Distillation_CVPR_2022_paper.pdf)：真类/错类条件 KL 已拆分；本次 NLL2 与余类损失是在固定指定竞争类上的后验审计，不是新蒸馏损失。
- [Yang et al., NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/aa31dc84098add7dd2ffdd20646f2043-Abstract-Conference.html)：特权特征蒸馏中，教师特权信息预测力提高不必然单调改善学生；线性理论与排序数据的结论不能直接外推 HAR。
- [Furlanello et al., ICML 2018 BAN/DKPP](https://proceedings.mlr.press/v80/furlanello18a.html)：错类概率置换及保留分布统计量已研究；镜像矩阵特殊控制应以真实训练权重和共同轴循环为边界。
- [Zhu et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/cf5c369c1bc070361477008e3f5210ed-Abstract.html)：KD 个别类损伤也有先例。 [Micaelli & Storkey, NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/fe663a72b27bdc613873fbbb512f6f67-Abstract.html) 已有训练决策边界相关研究，不能宣称首次边界蒸馏。
- [Diaconis & Sturmfels, 1998](https://www.math.ucdavis.edu/~deloera/MISC/LA-BIBLIO/trunk/Diaconis/Diaconis8.pdf)：2×2 行列守恒循环已有数学先例；镜像构造是受控工具，不是新数学。

## 复跑与文件
`python audit.py --root "D:\Work\毕业论文" --zip <原完整配对ZIP路径> --out <新的空目录>`。需要 numpy/pandas/scipy。结果表 intervals.csv（联合自举）、person_state.csv（逐人）、seeds.csv、classpair.csv、other_winner.csv（每个固定真类/竞争类条件下O状态实际获胜类净变化，不能简单跨支持求和）、qa.csv。sensitivity.csv 为对逐人表的留一敏感性计算。原始输入只留索引、不复制。没有定主方法。

### 事后更宽区间敏感性
另以50,000次独立库内抽样核查I的O指标。close 的 95%、98.333%、99%区间分别 [+.204,+2.487]、[−.015,+2.787]、[−.102,+2.919] pp；共同支持 close−notclose 对应 [+.619,+7.504]、[+.231,+8.634]、[+.044,+9.070] pp。前者在示例性三端点 Bonferroni 宽度下跨零，后者虽仍为正但受 AICOS 明显驱动，不是预注册多重校正或全新独立验证。见 interval_sensitivity.csv。