# 轻量惯性 HAR 应该与谁比较

2026-12-28　[上轮主表](../review_20261227/README.md) · [四库诊断](README.md) · [参数和乘加明细](results/student_cost.csv)

**同规模首选 TinierHAR，更小规模首选 LITEWAY Light，直接的跨传感器蒸馏先例首选 TSAK。** 验证容量效应时，先用已有 CNN 的半宽、原宽、双宽控制结构。验证蒸馏方法时，同一行的学生必须相同。三种比较分别回答容量、结构和监督的问题。

## 1　小模型是否获益更多

[上轮协议](../review_20261227/comparison/protocol.md) 中 CE、经典 KD、低剂量 KD、DKD 适配、DIST、BTKD++ 适配、Mass、Signal 都部署相同的 6,789 或 6,854 参数学生。经典 KD 等损失可以用于多种规模的学生。HMKD 论文中 CNN 的 13.5 万至 13.8 万参数只属于该论文的具体学生。当前项目没有在相同协议下和这款大 CNN 比过，尚不能主张在更小规模下持平。[HMKD 表 II、VI](https://nottingham-repository.worktribe.com/file/47944619/1/TNNLS-2024-P-33432%201#page=8)

早期有两库同时改变学生宽度的[独立实验](../motion_kd/capacity/protocol.md)。下表取共同步数，计算完整教师目标 E25 减同宽 CE 的逐人宏 F1 差。E25 使用原始窗口教师评分，监督权重 25%。当时的教师评分、增强对应、步数和部分评价窗与现表不同。

| 旧评价 | 半宽约 2K | 原宽约 6.8K | 双宽约 25K |
|---|---:|---:|---:|
| [MotionSense 原评分](../motion_kd/capacity/results/levels.csv) | −0.933 | +0.069 | +1.702 |
| MotionSense 同一批人的其他录制 | −1.114 | −0.786 | −0.109 |
| [WISDM 五类](../motion_kd/capacity/results/WISDM/levels.csv) | −1.847 | −1.089 | −0.577 |

这里最小学生受旧蒸馏方案的损失最大。这提供了检验 Mass 能否减轻小模型受损的动机。若只赢弱蒸馏配方、输给同宽 CE 或无教师平滑，只能称减轻特定配方的损失。旧结果没有测试 Mass 或 Signal 的宽度交互。

## 2　按本地输入重新核算模型规模

沿用 100 点、三轴加速度、由加速度计算模长和差分模长，共五路输入。固定六分类时，每窗乘加仅统计卷积、线性层与 GRU 的矩阵乘加，包含注意力的打分层。参数按可训练标量计，含偏置和归一化仿射参数。未计预处理、归一化运算、非线性、逐元素操作和聚合。外部两款是基于作者公开代码的结构换算，未在四库训练、未实测延迟。

| 学生 | 参数 | 每窗 MAC | 角色 |
|---|---:|---:|---|
| LITEWAY Light | 1,557 | 71,742 | 极小外部卷积学生 |
| 本地 CNN 半宽 | 1,990 | 38,672 | 隔离容量效应，观察监督过强的风险 |
| TinierHAR | 6,517 | 214,892 | 与现有学生最接近的外部结构 |
| 本地 CNN 原宽 | 6,854 | 126,304 | 主比较学生 |
| 本地 CNN 双宽 | 25,222 | 448,448 | 较大模型参照，不能冒充 HMKD 复现 |

本地 CNN 比 TinierHAR 多 337 个参数，所计乘加少约 41%。半宽 CNN 比 LITEWAY Light 多 433 个参数，乘加少约 46%。两个比较均体现存储和计算的取舍。速度、峰值内存和能耗需同一硬件实测，可以借鉴 [HARENA 的资源比较](https://arxiv.org/pdf/2606.13194)。

- [TinierHAR 论文](https://arxiv.org/pdf/2507.07949) 在 14 库比较轻量架构，包含 MotionSense。使用深度可分离卷积、双向 GRU 和注意力。根据[模型](https://github.com/zhaxidele/TinierHAR/blob/main/models/TinierHAR.py)与[默认配置](https://github.com/zhaxidele/TinierHAR/blob/main/configs/model.yaml)，输入路数为 $C$、类别数为 $K$ 时，参数为 $2479+768C+33K$。
- [LITEWAY 预印本 `4.2](https://arxiv.org/pdf/2608.09421#page=4) 的 Light 约 6.5K 是 16 库平均。按[模型](https://github.com/dominique-nshimyimana/liteway/blob/main/models/LITEWAYlight.py)及[默认配置](https://github.com/dominique-nshimyimana/liteway/blob/main/configs/model.yaml)，参数为 $439+184C+33K$。同一个投影调用两次，计一份参数、两次计算。
- [统计脚本](student_cost.py) 实例化本地 CNN 核对历史台账。对外部网络独立按层计数并核对公式，未执行外部代码。三路和五路、五类和六类的结果见 CSV。

## 3　哪些蒸馏工作最贴近

**最贴近传感器约束的 TSAK** 将双手多传感器监督给单手三轴加速度 CNN，学生只有 2.69K 参数。其两阶段语义分类器从冻结神经教师的内部表示学习，当前树教师缺少对应的隐表示。Smart Factory 和 OpenPack 是工业动作，评价按会话跨用户设计。[原文表 3–5](https://arxiv.org/pdf/2408.14146#page=9)

| 同一三轴学生 F1 | 无蒸馏 | 普通 Logit | SC-Logit | 对普通 Logit 增量 | 对表内最佳非语义蒸馏增量 |
|---|---:|---:|---:|---:|---:|
| Smart Factory 右手 | 75.94 | 76.16 | 81.34 | +5.18 | +2.47 |
| Smart Factory 左手 | 65.16 | 67.44 | 72.83 | +5.39 | +2.54 |
| OpenPack | 66.06 | 70.60 | 76.56 | +5.96 | +0.85 |

最后一列对应 Combi-Rep。TSAK 依赖神经教师的中间表示，适合作跨传感器研究先例。直接比较完整方法需另设神经教师组。

[Yang 等的 microHAR 附录 A.6 表 17](https://arxiv.org/pdf/2612.19694#page=24) 固定同一教师，十个学生中仅三个从经典 KD 获益。8.4K 的 MicroBi-GRU 提高 0.06 点，9.6K 的 TinierHAR 降低 0.14，45.4K 的 MLP-HAR 提高 1.06。该表使用九路输入、按人五折、单种子、加权 F1，且混合了不同架构，不能据此推断容量因果效应。

## 4　最小验证方案，尚未训练

1. **先看容量。** 三种宽度均跑 CE、内部平滑参照、低剂量 KD、Mass、Signal。同输入、折外教师、划分及训练流，分别在内层选参。先计算同宽 Mass 减低剂量 KD，再比较半宽和双宽的增量。另报 Signal 减 Mass。只有小模型自身获益、增量差也稳定为正，才支持小容量受益更多。若主张小模型不劣于大模型，需事先确定可容忍损失并检验区间下限。
2. **再补强基线。** 优先给 [DKD](https://arxiv.org/pdf/2203.08679#page=5) 真类与非真类独立系数，加入 [Logit Standardization KD](https://openaccess.thecvf.com/content/CVPR2024/papers/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.pdf#page=5) 检查分数尺度解释。提前锁定等额搜索预算。若加入 [OFA-KD](https://proceedings.neurips.cc/paper_files/paper/2023/file/fb8e5f198c7a5dcd48860354e38c0edc-Paper-Conference.pdf#page=5)，配同出口无教师对照并列训练开销。
3. **最后换结构。** 先 TinierHAR，再 LITEWAY Light。每个学生都跑 CE、低剂量 KD 和冻结候选。比较同一学生内的增量，另报跨结构的最终性能。现有四库只作开发，保留独立人群确认。

当前 Signal−Mass 区间下端距均值约 0.53 点。可把 +0.5 点当作内部筛选目标、+1 点当作争取的性能增量，同时检查留一库方向、同档对照和配对区间。两者均非显著性界限或发表门槛。

**检索依据。** InsightPro 知识蒸馏领域全量导出含 191 条洞见、175 条难题、1,063 张来源卡。重点参考 knowledge-distillation-I0207、P0202、P0006 和来源卡 194373、342097、339521、183480、197412，分别核对容量约束、基线公平性与部署成本。通过 TSAK 的引文检索补充 LITEWAY，具体结果以链接原文和项目台账为准。
