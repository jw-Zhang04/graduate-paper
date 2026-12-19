# 同类教师分数置换的先例与下一轮对照

针对本科线 f91848d。建议把贡献写成在固定极小学生、视频素材组隔离条件下，检验教师给不同短片的相对置信信息需要多细。已有论文分别覆盖二分类同类内置换、按置信度分组置换和样本级平滑，不能据此声称首次提出这些方法。

## 最接近的研究

| 原始文献与官方 PDF | 已完成的干预与本研究边界 |
| --- | --- |
| Hyunsu Go, Sumin Lee, Eunsu Go, Jinyong Jun, Minjeong Kim, Kyeonghun Kim, Hyuk-Jae Lee, Nam-Joon Kim (2026). [Gaze-Only Reading-Goal Classification via Knowledge Distillation From a Word-Aligned Teacher](https://arxiv.org/pdf/2612.00679). arXiv:2612.00679，[作者注明 IEEE ICCE 2027 已接收](https://arxiv.org/abs/2612.00679)。 | 最直接的先例。第 3 页及第 4 页表 III，二分类阅读任务中，在真实类别内循环错配教师 logits。事后三个配对种子的平衡准确率，逐条对应 62.32%，同类打乱 60.42%，硬标签 58.57%。该结果以读者为聚类单位，指标与本项目 macro-F1 不同。 |
| Jiahao Xu, Wei Shao, Lihui Chen, Lemao Liu (2023). [DistillCSE: Distilled Contrastive Learning for Sentence Embeddings](https://aclanthology.org/2023.findings-emnlp.547.pdf). Findings of the Association for Computational Linguistics: EMNLP 2023, 8153–8165. | 第 3.2 节式 5–6 及表 3。对每个锚句的候选相似度排序，按置信度分组并在组内置换，Group-P 用累计概率确定组别。置换发生在候选句之间，本项目在同类训练片之间。 |
| Freya Behrens, Lenka Zdeborová (2026). [Dataset Distillation for Memorized Data: Soft Labels Can Leak Held-Out Teacher Knowledge](https://proceedings.iclr.cc/paper_files/paper/2026/file/ff16a9219e0e6bc5f30c1ed58262addd-Paper-Conference.pdf). ICLR 2026. | 正式版第 5.1 节图 5A。使用另一条同类输入的软标签来破坏样本对应关系，关注记忆信息与可恢复性。 |
| Zhilu Zhang, Mert R. Sabuncu (2020). [Self-Distillation as Instance-Specific Label Smoothing](https://proceedings.neurips.cc/paper/2020/file/1731592aca5fb4d789c4119c65c10b4b-Paper.pdf). Advances in Neural Information Processing Systems 33. | 已从样本特异性标签平滑角度解释自蒸馏。不能把样本级置信作为新的蒸馏原理。 |

## 已验证可以在接近的扰动幅度下跨档错配

只读取四折的训练分配表。对短片原图和翻转分别计算教师真类概率 q = sigmoid((2y−1)·logit/2)，再计算换入供体前后的差值 Δq。每个折、类别、映射单独匹配两个视图合并后的平均绝对差和均方根差。4 折 × 2 类 × 3 套映射共 24 个单元，8,316 为重复分配次数。

| 分配方式 | 跨档次数 | 跨素材组次数 | 平均绝对差 | 均方根差 | 平均秩相关 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原同类全打乱 | 4,172 | 8,012 | 0.058997 | 0.085545 | −0.0068 |
| 原同档打乱 | 0 | 7,992 | 0.037624 | 0.063717 | 0.7476 |
| 新候选映射 | 4,172 | 7,992 | 0.037625 | 0.063716 | 0.4985 |

先用线性分配跨档交换供体，再在相同接收档内交换供体以缩小差距。保持同类、一一对应、不取自身、原图与翻转成对，同一接收片是否跨素材组与原同档方案一致。各单元与同档方案相比，两项差距最大分别为 5.44×10⁻⁶ 和 6.57×10⁻⁶。秩相关先对每片两个视图取均值，再于单元内分别求 Spearman 系数，最后按分配次数加权。

**解释边界**　置换保留边际分布，合并视图有 E[(Δq)²] = 2 Var(q)(1−ρ)，其中 ρ 是原始和供体概率的 Pearson 相关系数。匹配均方根同时约束了线性相关。逐片幅度、难度分布与秩相关仍可变化，两个方案逐视图绝对差的平均变化还有 0.02732。训练后若有差异，可以质疑仅靠这两个总体矩就能解释原效果。不能单独归因于跨档，也不能把不显著当成等效。

**原方案与执行状态**　[后续实测](../../../training_audit_20261212/MECHANISMS.md)已覆盖原四折的 36 个等幅学生，另有修正素材划分的配对复核。以下保留训练前方案。原计划新设一组，冻结 T=2、λ=0.5、第 30 轮及原配对种子，4 折 × 3 种子 × 3 映射共 36 次。主比较为新映射与同档打乱，次比较为新映射与同类全打乱。沿用素材组配对区间，同时检查暴力漏判、非暴力误报、AUC 和 NLL。旧训练入口校验不跨档，需要单独命名新条件并校验新约束，保留历史输出。

同档留一均值也需精确表述。若档内有 n 条，留一均值 mᵢ = (n·平均值−qᵢ)/(n−1)。它相当于均匀选择其他供体时的期望目标，仍含有与自身概率反向的极小变化，不能称为彻底删除自身信息。

## 复算

**本地复核发现映射不唯一。** 2026-12-12 在 NumPy 1.26.4、SciPy 1.11.4 重跑，四折分别有 7、90、4、75 次供体变化，共 176/8,316。原表与重算表均满足全部约束。重算的 MAE、RMS 分别为 0.03762514、0.06371655，平均秩相关 0.4990。原因未定位。以 ZIP 原表为准，已保留[本机与原表不同的全部配对](local_differences.csv)。原包只检验可行性，不能将重生成视作完全相同的训练干预。

在本目录运行，需要 Python、NumPy、pandas、SciPy 和仓库 f91848d。命令只在指定输出目录中写入新分配表、单元审计表和汇总，不训练学生，不用验证或留出片的结果。

```bash
python matched_donor.py --repo ../../../../.. --out ./results --verify-existing
python matched_donor.py --repo ../../../../.. --out ./recomputed
```

第一条复核冻结的原表，不写入。第二条在新目录重建可行映射。已生成结果见 [汇总](results/summary.json) 与 [24 单元审计表](results/cell_audit.csv)，四份 candidate_fold 文件为候选供体分配表。
