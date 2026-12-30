# 第二轮知识蒸馏验证 · 完整实验数据交接

**状态：训练、计分、统一数据汇总、独立复算及来源审计全部完成（2026-12-30）。** 本页是交接索引与实验完整性记录，不新增科学结论或排名。原始预测、教师权重、代码及报告保持原位；无需另复制大型资料。

## 1. 先读哪几份文件

- [统一逐库/方法/容量/预算指标](tables/levels.csv.gz)；[统一配对对比及区间](tables/contrasts.csv.gz)：首选两张表。按 `stage`、`design`、`experiment_teacher_family`、`width`、`budget`、`ds` 筛选，不跨不等价设计混算。
- [逐受试者六种子平均](tables/scores_person.csv.gz)；[逐受试者逐种子明细](tables/scores_person_seed.csv.gz)：保留全部重复结构及来源行。
- [字段、单位、主键、分层与来源清单](tables/table_manifest.json)：查看表头定义、各原表 SHA256、单元格来源和不可混用的指标。
- [完整性审计](coverage_audit.json) · [来源与文件哈希](provenance_manifest.csv) · [源端隔离专项审计](source_isolation_audit.json) · [合表独立复算验收](integration_independent_audit.json)。
- 早于汇总已存在的本地研究文档：[四阶段复核报告](../REVIEW_20261230.md) · [本地简版结果目录](../results/README.md)。这里不重复分析或改写其结论。

## 2. 冻结实验覆盖

| 阶段 | 范围 | 完整预测分片 | 方法×分片输出 | 说明 |
| --- | --- | ---: | ---: | --- |
| 1：树教师选择 | 4库 × 4外折 | — | — | 24组源折树记录，16项教师配方锁；40份人员映射 |
| 2：机制固定预算 | AICOS、KU、MOT、WISDM | 384/384 | 4,128/4,128 | 6种子、2宽度、1200/2400步，固定监督配方；含合法轮换对照 |
| 3：公平独立选参 | 四库 | 192/192 | 2,112/2,112 | 352种独立参数锁、3,168条源端校温记录；594项外层固定锚点逐位重用，1,518项新增外层拟合 |
| 4：神经教师固定验证 | KU、MOT | 192/192 | 2,304/2,304 | 6种子、2宽度、1200/2400步；80份成对教师检查点、160个3/6轴教师网络，每个600步；64教师温度 |
| 合计（2–4） | 同一开发人群重复比较 | **768/768** | **8,544/8,544** | 逻辑输出，不能直接称为8,544次独立训练；不含源端教师、内层选参拟合。 |

- 四库共有112名受试者及38,267个评价窗口：AICOS 22人/2,467窗，KU 18人/3,684窗，MOT 24人/10,709窗，WISDM 48人/21,407窗；神经教师复验使用其中KU/MOT的42人/14,393窗。**不是154名独立人群。**
- 学生宽度1、2分别为约6.8K和25K参数。固定预算1200、2400均执行完整退火周期；选参阶段各方法在源端独立选择600/1200/2400及允许的强度，实际锁值可以不同。外层种子9101–9103、9201–9203；内层种子24101–24103。WISDM原生类别5，其余6。
- 训练时间：阶段2于12-29 17:21完成，阶段3于22:44前完成，阶段4于12-30 00:12完成，三阶段均保持原始日志。[固定训练](../runs/fixed_launch_20261229_150037.stdout.log) · [选参训练](../runs/performance_launch_20261229_173113.stdout.log) · [神经教师训练](../runs/neural_launch_20261229_224452.stdout.log)。成功运行的stderr均为空；早期启动失败记录仍保留，不覆盖。

## 3. 统一数据表（不同统计层级分表）

| 文件 | 行数 | 统计层级 |
| --- | ---: | --- |
| [scores_person_seed](tables/scores_person_seed.csv.gz) | 55,296 | 28,416固定 + 14,784选参 + 12,096神经；每受试者×种子×方法×配置 |
| [scores_person](tables/scores_person.csv.gz) | 9,664 | 六种子均值：9,216真实方法组及448派生轮换均值 |
| [levels](tables/levels.csv.gz) | 486 | 逐库、等库总览绝对指标 |
| [levels_by_seed](tables/levels_by_seed.csv.gz) | 2,916 | 逐库逐种子绝对指标 |
| [contrasts](tables/contrasts.csv.gz) | 9,360 | 同配置受试者配对对比、描述性区间 |
| [contrast_by_seed](tables/contrast_by_seed.csv.gz) | 7,680 | 同配置逐种子对比 |
| [pooled_confusion_F1_by_seed](tables/pooled_confusion_F1_by_seed.csv.gz) | 2,916 | 合并混淆矩阵F1，独立于人均宏F1 |
| [pooled_confusion_F1_contrasts](tables/pooled_confusion_F1_contrasts.csv.gz) | 1,280 | 合并混淆矩阵配对F1 |
| [omit_one_person](tables/omit_one_person.csv.gz) | 25,648 | 留一人敏感度 |
| [omit_one_library](tables/omit_one_library.csv.gz) | 976 | 留一库敏感度 |

统一表合计116,222行，是上述不同统计层级的行数相加，不是独立样本数。每行含原表和源行号。不复制原始预测、全部轮换表、锁表及温度表，统一索引到下节实际来源。

## 4. 原始证据与复现入口

| 内容 | 权威本地文件 |
| --- | --- |
| 冻结实验合同与矩阵 | [README](../README.md) · [阶段3协议](../PERFORMANCE_STAGE3.md) · [神经教师协议](../NEURAL_STAGE4_PROTOCOL.md) · [运行验收](../NEURAL_STAGE4_RUN.md) · [计分合同](../STAGE5_SCORING.md) · [768行预期矩阵](../stage5_expected_matrix.csv) |
| 树教师 | [teacher_lock](../teacher_lock.csv) · [teacher_summary](../teacher_summary.csv) · [teachers.py](../teachers.py) |
| 固定预算 | [原始预测目录](../runs/fixed/) · [原始计分完整目录](../runs/analysis/fixed/) · [原始预测清单](../runs/analysis/fixed/input_manifest.csv) · [等剂量轮换](../runs/analysis/fixed/rotations.csv) · [mechanism.py](../mechanism.py) |
| 独立选参 | [内层全部候选](../runs/performance/inner/) · [权威锁352项](../runs/performance/locks.csv) · [源端记录3168条](../runs/performance/calibration_sources.csv) · [源端选择审计](../runs/analysis/performance_review/selected_source_audit.csv) · [学生温度](../runs/analysis/performance_review/source_temperatures.csv) · [来源](../runs/analysis/performance_review/source_provenance.csv.gz) · [外层预测](../runs/performance/outer/) · [正式评分完整目录](../runs/analysis/performance_review/) · [perf3_run.py](../perf3_run.py) |
| 神经教师固定复验 | [预检](../runs/neural/source_preflight.json) · [教师及嵌套校温缓存](../runs/neural/teachers/) · [外层预测与JSON](../runs/neural/fixed/) · [正式评分完整目录](../runs/analysis/neural/) · [neural_stage4.py](../neural_stage4.py) · [neural_oof.py](../neural_oof.py) |
| 计分与整合脚本 | [stage5_score.py](../stage5_score.py) · [stage5_report.py](../stage5_report.py) · [stage5_integrity.py](../stage5_integrity.py) · [integrate_tables.py](integrate_tables.py) |

从项目根 PowerShell 验收现有统一表（不会重训、不会覆盖数据）：

```powershell
Set-Location -LiteralPath 'D:\Work\毕业论文\studies\kd_joint_20261220\validation_20261229'
& 'D:\Work\毕业论文\.venv\Scripts\python.exe' -B integrated_20261230/integrate_tables.py verify
```

完整来源文件、相对路径、大小及SHA256汇总见 [provenance_manifest.csv](provenance_manifest.csv)（15,613条唯一相对路径；以清单记录的基目录解释）；三组正式计分为 `runs/analysis/fixed`、`performance_review`、`neural`，不要因目录名带review就误判为草稿。

## 5. 独立验收结果及边界

- 768份原始预测与正式计分清单全部匹配；55,296行逐人逐种子评分直接从logits复算，最大数值误差约5×10⁻¹¹；2,136个原生混淆矩阵整数逐项相等。正式评分的代码、数据指纹与冻结矩阵匹配。
- 阶段3的14,256份源端候选预测重新计算，928个强度和1,056个时长候选分数、352个最终锁全一致；3,168条校温来源指向3,096个唯一文件，均核对人员与折；352个学生源端温度最优性校验通过。48条内层通道实际拟合没有对应外折及内层验证人参与。但树教师增强配方在各外层的完整三折源池先选定，内层验证折可能参加该较早步骤，**不得宣称全部上游选择均在每条内层验证路径重新嵌套**。
- 前置树教师、4库输入指纹、8个神经教师源池、80份成对权重、64个教师温度均审核。神经教师192组CE及192组LS10的预测和固定阶段对照逐位一致。阶段3的594项复用与原固定锚点完全一致。
- 10张合表来自30份正式源表，1,574,468个原字段逐一一致、科学主键及来源行唯一。独立从逐人种子明细复算人均、逐种子指标和配对符号计数。描述性区间端点无损保留，未将其当成新独立区间。本地 `results/` 11份复制表中10份逐字节一致，另1份（locks.csv）仅LF/CRCRLF换行不同，352×6字段完全一致；权威锁仍在runs目录。
- 阶段2/3保存的是人员、标签顺序，无独立窗口ID，不能独立排除同人同类窗口内部置换；阶段4保存原始评价行号并已全部核对。所有数据均为已经用于开发的既有库，无新外部受试者。四库和两库的 All 不等同；固定预算和自选预算不等同；原始概率、学生源端校温概率、教师训练目标温度不能混用。重复种子、折、窗口、轮换及同人跨阶段不构成独立人群，也不作跨阶段总排名。

至此本轮计划训练、评分、整理与验收无未完成分片或缺失锁。结论另由研究者根据上述固定证据判断；不以数据整理代替论文贡献审查。
