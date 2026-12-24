# 六轴教师的哪些知识能让三轴学生给新用户少判错？

[实验索引](README.md) · [数据与复算](mechanism_20261222/reproduce.md) · [最近四轮的主检验](mechanism_20261222/projection/boundary/matched/groups/crossed/difficulty/README.md)

**结论**　学生更容易吸收与训练人员对应的混淆偏好。迁移到新用户后，判断改变既能纠错也能破坏。等幅度下按运动信号分配人员差异通常比统一收缩好，但相对直接清零人员差异和普通标签平滑，保留这些差异没有稳定净收益。

## 研究框架

从[双传感器对照](../har_distillation_20261220/README.md)出发，第二路加速度换成角速度，教师留人宏 F1 提高 16.40 点，学生只提高 0.03 点。研究追问这个落差出现在哪个环节。

| 环节 | 固定什么，改变什么 | 证据 |
|---|---|---|
| 训练期信息 | 教师可用六轴，部署学生只用三轴加速度。分别训练各库，外测人员隔离 | [教师质量与独立选步](mechanism_20261222/motion_teacher/budget/comparators/README.md) |
| 目标干预 | 固定训练窗和配对随机性，分开改变人员均值、窗间关系、人与标签的对应 | [数学构造](mechanism_20261222/geometry.md) · [人内换窗](mechanism_20261222/projection/pairing/README.md) |
| 训练响应 | 比较原配和合法换配，分开检查拟合、训练时段和网络入口 | [原强度换配](mechanism_20261222/full_strength/README.md) · [训练阶段](mechanism_20261222/projection/boundary/matched/groups/crossed/timing/README.md) |
| 留人决策 | 逐窗记录错变对、对变错以及错类之间的改判，再看各动作和整个人的宏 F1 | [纠错与破坏](mechanism_20261222/correction/README.md) · [动作来源](mechanism_20261222/projection/relations/README.md) |
| 使用价值 | 对照等幅收缩、清零人员均值、普通标签平滑和主流蒸馏 | [基线与置换](mechanism_20261222/projection/boundary/matched/groups/crossed/rivals/README.md) · [清除错类偏好](mechanism_20261222/projection/boundary/matched/groups/crossed/difficulty/README.md) |

## 创新一　构造可单独改变信息内容和人员归属的蒸馏目标

例如教师在某人走路时常给楼梯较高概率。我们可以保留每窗走路的概率，单独改变这个人平均有多偏向楼梯，或只换这份偏好归谁。还可以保留不同走路窗之间的相对混淆强弱。每种合法目标都用同一训练方案重训学生。

| 同一人做同一动作时，其他动作的分配怎样变化 | 对齐各人的平均分配比例 | 保留各人原有平均分配比例 |
|---|---|---|
| 每次都用组内固定比例 | G | U |
| 保留各次呈现之间的非真类对数赔率差 | P（即 PG） | E（完整教师） |

- 要判断**保留人员差异有什么影响**，用 [E−P](mechanism_20261222/factorial/README.md) 衡量恢复整套人员平均差异的效果，U−G 在去掉窗间变化时复核。E−U、P−G 检验窗间变化。两种顺序并列，防止把交互全部算到某一项上。
- 要判断**对应本人有什么影响**，在概率合法的前提下，重排各人跨动作的整套平均偏移。原强度比较实配 E 与可行换配 F。另共同缩小偏移，让全组都能互换，比较实配 V 与均衡重排（该实验的 R 与下文 Residual 不同）。复用同一供受关系的缩放对照见[换配实验](mechanism_20261222/full_strength/README.md)。

**创新落点**　[Zhao 等的 DKD，式 6–7](https://arxiv.org/pdf/2203.08679#page=4)已将真类和其余类别的蒸馏损失分开加权。[Qian 等，式 5–7](https://openaccess.thecvf.com/content/ICCV2025/papers/Qian_A_Good_Teacher_Adapts_Their_Knowledge_for_Distillation_ICCV_2025_paper.pdf#page=3)已分开处理类内均值和协方差。这里按人和动作分组，通过[概率投影与合法换配](mechanism_20261222/geometry.md)保留指定信息，从而在同一套学生训练中分别检验内容与归属。人员相关差异可能同时来自个体习惯、设备、佩戴和录制环境。[逐篇机制对照](mechanism_20261222/literature.md)

[P2 两步投影](mechanism_20261222/projection/README.md)进一步将每人每动作的平均目标对齐到 10% 标签平滑（LS10），保留指定的难度及错类赔率结构。[最优性和必要条件](mechanism_20261222/projection/joint/theory.md)只针对约束下的训练目标。后续把均值偏移平方量正交拆成真类难度和错类偏好，分别用清除、轮换检验。P2 是严格清零的参照，Residual 和 Shrink 允许非零人员偏移。

## 创新二　区分学生学到的偏好和新用户真正得到的收益

**训练响应不能代替留人表现。** [156 个可换配组合](mechanism_20261222/full_strength/cells.csv)中，153 个原配响应更强，其中新用户宏 F1 下降 86 个、提高 67 个。组合是折与种子的实验格。恢复完整人员均值时，[五库树教师](harbox_20261222/results/combined.csv)平均低 0.819 点。换成深度教师后，[相同三库 164 人](mechanism_20261222/correction/teachers.csv)的代价从 0.903 缩到 0.214 点，主要来自少改错。不能把完整均值的代价全部归给身份对应。

**监督的分配方式影响损失。** 最近四轮用 KU-HAR、MotionSense、WISDM、AICOS-HAR 共 112 人，四折、六种子，38,267 个留人窗。按种子、人、库依次等权。R 按加速度信号相似性保留人员平均差异，S 将粗分组的人员差异统一缩小到相同总体幅度。RD、SD 各自固定每窗真类概率，消去同人同动作的平均错类偏好，剩余幅度可不同。

| 原生宏 F1 差，点 | R−S | RD−SD | R−P2 | R−LS10 |
|---|---:|---:|---:|---:|
| 新划分，内部共同选步 | +0.317 | +0.142 | +0.041 | −0.101 |
| 新划分，原预算 | +0.274 | +0.016 | +0.142 | +0.013 |
| 旧划分，原预算 | +0.117 | +0.027 | −0.094 | −0.327 |

- R 对 S 在 11/12 个库与条件组合提高宏 F1，12/12 少破坏同种子 P2 的正确判断。主分析 71/112 人、13/16 折提高。三套条件复用了人员，部分预测相同。
- 清除 S 的偏好在主分析提高 0.188 点，轮换错类位置提高 0.197 点。清除 R 只提高 0.013 点。支持统一收缩留下了部分误导关系。两种清除效果之差的描述区间跨零，保留下来的关系是否独立有益仍不确定。
- 主分析 R 比 S 的准确率高 0.272 个百分点，其中走路与楼梯互误减少贡献 +0.223，上下楼方向错误抵消 0.034。旧划分走路与楼梯项反向。测试出错的动作也可能受到[其他训练动作](mechanism_20261222/projection/relations/README.md)影响。

## 哪些解释和方案可以停下

| 证据 | 对研究的影响 |
|---|---|
| [训练入口](mechanism_20261222/projection/boundary/matched/groups/crossed/route/README.md)与[独立复算](review_20261224/README.md) | 编码器额外纠错由同种子参照的 +0.189 降到其他种子的 +0.055 个百分点。不能说编码器承担了 94% 的有效知识。不稳定窗占正误分歧的 66.34%，分歧时 R 胜率 52.88%，没有证明定向纠错。 |
| [保护约束](mechanism_20261222/projection/postmix/retrain/README.md)、[筛选](mechanism_20261222/projection/relations/README.md)、[Guard](review_9e5f09d/README.md) | 分别检验几何保护、提前选择和分类头调整。Guard 对 LS10 平均 +0.066 点，简单偏置也能接近。作为应用检验，停止追加门控和选路。 |
| [独立选步](mechanism_20261222/projection/boundary/selection/README.md)与[等幅分组](mechanism_20261222/projection/boundary/matched/groups/README.md) | P2 独立选步曾高于 LS10 约 0.145 点。共同预算、人员划分和教师改变会改变结论。保留硬标签与 LS10 作实际选型基准。 |

两项贡献分别回答如何检验、检验后发现什么。按[训练前约定](mechanism_20261222/projection/boundary/matched/groups/crossed/difficulty/protocol.md)，本轮没有方案达到继续提分的门槛。重复使用同一批外测人得到的机制证据仍需独立人群验证。

本科与期刊共用这两项贡献。动作分析、强教师和保护实验服务于机制验证。视频保留为方法来源，#112 正式题名以学校确认为准。助手完成的训练与复算不能记为学生本人独立复现。
