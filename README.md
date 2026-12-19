# 期刊研究｜辅助信号的训练来源与加速度预处理评价

**Publication scope** · [Current manuscript](studies/imu_next/partial_choice_20261212/manuscript_core_zh.md) · [Window expansion](studies/imu_next/mean_recovery/width/README.md)

This update includes research notes, code, figures and summary results. Raw inputs, local caches, new prediction archives and detailed participant-level tables are excluded. Links to local-only artifacts and replay commands requiring those files need the original research workspace.

**同一段声音给两种加速度处理各加多少分？** 研究分三步。先测训练来源改变了多少验证分差，再检验去均值删除的方向信息能解释多少变化，最后检查选择结果和自然留人代价。

| 阅读目的 | 入口 |
|---|---|
| 快速接手 | [一页交接](期刊线交接.md) · [现行框架与模型分工](studies/imu_next/paper_outline_zh.md) |
| 阅读论文 | [中文主稿](studies/imu_next/partial_choice_20261212/manuscript_core_zh.md) · [补充材料](studies/imu_next/partial_choice_20261212/manuscript_supplement_zh.md) |
| 核对证据 | [同窗改判与反例](studies/imu_next/mean_recovery/paired/README.md) · [方向恢复与泛化](studies/imu_next/mean_recovery/README.md) · [内层选型](studies/imu_next/generalization_20261212/selected.csv) · [统计推导](studies/imu_next/stat_review/math.md) · [跨传感器实验](studies/imu_next/reviewer_followup/README.md) |

## 历史实验与文档导航

<details>
<summary>2026-12-03 早期结论和复算入口（队列与候选不同）</summary>

**训练时听过的声音，会给两种加速度处理各加多少分？** 在 ExtraSensory 的 55 人、1,236 个相同测试窗上，8 树模型中，复用训练音频使保留发布尺度与统一 g 的宏 F1 分别提高 33.38 和 26.44 个百分点。两种处理都受益，加分差距改变了排名。按平台标准化的 SVM 中，两种处理各提高 5.89 点，排名保持不变。[历轮实验复盘与逐类结果](studies/cross_study_brainstorm_20261202/reassessment_20261203/README.md)

**验证方式会改变选择吗？** 在 ExtraSensory 的 2,493 个外层窗上，另段验证比同段验证选出的处理高 2.12 个宏 F1 百分点，相对固定统一 g 高 0.19 点。OPPORTUNITY 的两种选法在 28,440 个窗上交付相同预测。SHL 卫星表示与 Wi-Fi 的对照出现相反方向：改按另一次更新验证，选出的表示在第三次更新的 1,038 个目标秒上低 0.24 点。三处留出的单位分别是录制、活动场次、无线更新。[外层选择与固定基线](studies/journal_confirmation_20261203/selection/REVIEW.md) · [OPPORTUNITY](studies/opportunity_rank_20261203/README.md) · [SHL 更新级对照](studies/imu_next/shl_natural_context_20261203/README.md)

**只改训练音频，能不能让研究者选错处理？** 在原 277 个同人同类三元组上，固定内层训练锚窗的动作和纬度，只换其 52 项音频摘要，两种锚窗设置下三折都改选。按所选候选在原 2,493 个外层窗计分，分别高 1.73 和 2.12 个宏 F1 百分点。固定统一 g 仍得到相近成绩。四格内层逐窗预测已补档。[实验结果、协议与独立复核](studies/imu_next/outer_audio_source_20261203/README.md)

单位核验给主线提供物理参照。少标注的相反动作迁移有独立的研究问题与实验。知识蒸馏材料见[毕业论文主分支](https://github.com/Sparkling-Flames/graduate-paper/tree/main)和[任务 #112](https://github.com/Sparkling-Flames/graduate-paper/issues/112)。

## 2026-12-03 独立复核与新增实验

本轮独立复算固定上下文和外层选择结果，补做 SHL 的 GPS × Wi-Fi 训练通道交叉实验，并追查完整无线测量与六列特征各自的时间来源。结果支持继续形成一篇范围明确的实证稿件；平台构成会改变排名表述，固定 g 已接近外层选择策略，SHL 提供了有解释力的边界。[完整结论、论文框架与后续优先级](studies/journal_confirmation_20261203/README.md) · [主要结果图](studies/journal_confirmation_20261203/confirmation_results.png) · [实际重训与原始来源核查](studies/journal_confirmation_20261203/shl/AUDIT_REPORT.md)

后续用固定版本的十份输入重跑 Pro 的两个评分脚本，另从原始加速度重训按平台标准化的 RBF，并逐一删人重算平台构成交叉点。两份外部意见分别针对 233ad1b 和 67b5cb0。[意见原文、原包及本地复算入口](studies/journal_confirmation_20261203/novelty_review/README.md) · [按时间查找历轮审查](studies/deep_review_20261202/INDEX.md)

</details>

| 要回答的问题 | 阅读入口 |
|---|---|
| 如何从早期动作确认、时间溯源走到今天的问题？ | [相同误报下的事件与时延](experiments/fogstar_matched/README.md) · [确认时钟与证据跨度](experiments/confirmation_limits/README.md) · [DAGHAR 原始时间修订表和简单查找](experiments/recording_provenance/README.md) · [当时的独立审稿](docs/DAGHAR选题独立审稿_20261130.md) |
| 提示词 1、2、7 实际如何逐份执行，哪些方向保留了反例？ | [逐份阅读、设计、迭代与结果](studies/prompt_cycle_20261130/README.md) · [后续 Prompt 7 的逐项产出](studies/codex7_20261201/README.md) |
| 当时关于单位、可用字段与独立研究方向的争议怎样得到检验？ | [52ec779 审稿分支原实验](studies/reviewer_audit_20261202/README.md) · [a291d9f 框架分支与补充对照](studies/paper_framework_20261202/README.md) |
| 哪些跨数据的联系值得保留，原始实验可从哪一层核对？ | [跨研究探索](studies/cross_study_brainstorm_20261202/README.md) · [逐类、逐平台与负对照复盘](studies/cross_study_brainstorm_20261202/reassessment_20261203/README.md) · [复审索引及此前 45 件附件](studies/deep_review_20261202/INDEX.md) |
| 少标注的相反动作生成值得继续吗？原先的失败解释能否复现和推翻？ | [独立审稿、低预算验证与第二厨房](studies/inverse_review_20261202/README.md) |
| 四条公开传感数据关系的先导结果是什么？ | [原始发现与协议（保留原结论）](studies/journal_discovery_20261202/README.md) |
| 同一批测试窗中，共享录制会改变单位处理的排名吗？完整多模态模型与普通归一化如何比较？ | [对 Pro 的独立复核与同人同活动配对实验](studies/imu_next/review_20261202/README.md) |
| 真实导出查完来源后还剩多少文件？已发表的多模态分类器对单位和划分有多敏感？ | [新导出链与 15 类分类重放](studies/imu_next/README.md) |
| 真实发布中单位在哪里丢失、是否已经影响下游特征？ | [同包双单位、下游特征重放与公开文件核验](studies/imu_intake_audit/README.md) |
| 去均值与来源借用各自解决什么、组合是否仍有增量？ | [最新交叉验证、反例与研究判断](studies/imu_validation_dec/README.md) |
| Pro 当时提出了什么、在哪些实验上成立？ | [原版 19 页报告](studies/journal_expansion_20261201/journal_direction_review_20261201.pdf) · [扩展实验归档](studies/journal_expansion_20261201/README.md) · [参考文献](studies/journal_expansion_20261201/REFERENCES.md) |
| 陀螺仪是否优于强加速度单路基线？ | [跨库同模型对照](studies/codex7_20261201/README.md) · [SHL 冻结外验](studies/codex7_20261201/external/README.md) |
| 能否比查版本多发现真实错误？ | [两份真实发布物与腕表配置核对](studies/codex7_20261201/release_audit/README.md) |
| 单位决定对后续识别有什么影响？ | [HAPT 六个冻结模型](studies/codex7_20261201/downstream/README.md) · [MotionSense 时段留出](studies/codex7_20261201/downstream/motionsense/README.md) |
| 原有规则与复核预算怎样设定？ | [早期外库实验](studies/journal96/README.md) · [HAR-PMD 协议与逐项分析](studies/journal96/har_pmd/README.md) |

各阶段目录保留当时的协议、代码、结果和决定。比较不同报告的数字时，请先对齐物理录制数、单位编码、自动处理份数和分组方式。多份编码、同日多部位以及同一模型的多个预测窗口均可能来自同一次运动。

两个较早的期刊分支提供了 78 份复核与框架材料。早期探索按原路径归档，包括逐份提示词实验、DAGHAR 时间溯源、动作确认机制和等误报验证。复跑 HHAR 时，用公开数据和提取脚本生成两套六轴窗口缓存。早期确认实验重放 OPPORTUNITY 时需原先的 round6_policy 模型缓存。HAPT、FoG 队列和期刊评分各有独立输入。[HHAR 窗口提取](studies/prompt_cycle_20261130/design/hhar_external/extract.py) · [确认实验依赖](experiments/confirmation_limits/run.py) · [期刊复算依赖](studies/journal_confirmation_20261203/novelty_review/README.md)
