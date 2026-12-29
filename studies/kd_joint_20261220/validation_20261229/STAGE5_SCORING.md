# 阶段 5：完整预测才可统计

本目录只读取阶段 2/3/4 冻结预测；不训练、不调参、不打开 UCI、外部库或历史模型。各阶段分开，不择宽度、训练周期或得分较好的方法。此文件是运行说明，不是结果。

## 运行（从 D:\Work\毕业论文 打开 PowerShell）

```powershell
$py = ".\.venv\Scripts\python.exe"
$d = ".\studies\kd_joint_20261220\validation_20261229"
# 仅做模拟测试 / 核对文件名数量，不打开真实预测。
& $py -B -X utf8 "$d\stage5_selftest.py" -v
& $py -B -X utf8 "$d\stage5_score.py" fixed --inventory
& $py -B -X utf8 "$d\stage5_score.py" performance --inventory
& $py -B -X utf8 "$d\stage5_score.py" neural --inventory

# 由总控等下方对应矩阵完整后再执行。每条命令生成一个全新的分析目录。
& $py -B -X utf8 "$d\stage5_score.py" fixed
& $py -B -X utf8 "$d\stage5_score.py" performance --source-oof "$d\runs\performance\calibration_sources.csv"
& $py -B -X utf8 "$d\stage5_score.py" neural
```

若阶段 3 源端 OOF 预测或索引尚不完整，不能声称校温后结果。可等待；确需先存完整矩阵的纯原始分数时，用 `performance --out "$d\runs\analysis\performance_raw"`，不传 `--source-oof`。之后的校温运行须使用不同空路径。其它阶段没有匹配的源端**学生**校温预测，不使用阶段 4 的教师温度代替。不能用外层窗口补拟合温度。除只数文件的 `--inventory` 外，任何缺片、错人、错标签、错锁或错来源均报错，不生成正式结果目录。若发现失败，仅保留未发布的临时审核痕迹；不按缺失子集出表。统计命令仅用 CPU；可设 `$env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"` 限制线程。

## 预定分母及独立核对

[stage5_expected_matrix.csv](stage5_expected_matrix.csv) 是**运行前**固定的 768 行清单；每行是一个预测文件，列出必要目标名称和原生类数。SHA-256：`3c22662c1c4c862dfdb01d33cc62a5e42f4ee63f37a0de8d1168dbd4a94a721f`。两套学生宽度均不与另一宽度平均。外种子 9101–9103 / 9201–9203，四个人员折。

| 分析 | 预期预测分片 | 方法-分片单元 | 输入要求 |
| --- | ---: | ---: | --- |
| 阶段 2 `fixed` | 384 | 4,128 | 四库 × 四折 × 六种子 × 两宽度 × 1200/2400 步。11 臂（WISDM 为 10 臂），含所有原生非零错类循环位移、CE/LS10。|
| 阶段 3 `performance` | 192 | 2,112 | 四库 × 四折 × 六种子 × 两宽度；每方法独立选择强度和步数。11 臂，352 个外折×宽度×方法锁；可有与阶段 2 完全匹配的训练复用，不把 2,112 称为新增拟合数。|
| 阶段 4 `neural` | 192 | 2,304 | KU、MOT × 四折 × 六种子 × 两宽度 × 1200/2400 步，每分片 12 臂及独立训练的 CE/LS10；需同名 JSON、源侧 OOF 及配对教师记录。固定强度，非独立调参表。|

四库原始评价表：AICOS 22 人/2,467 窗、KU 18/3,684、MOT 24/10,709、WISDM 48/21,407；合计 **112 人、38,267 窗**。阶段 4 为 **42 人、14,393 窗**。每人属于唯一外折；评价行数不等于独立样本数。按原生类别顺序逐行核对 person/y，若有原生 row，则核对整库评价表位置；阶段 2 原文件没有独立窗 ID，相同人、同一标签内部误置换单靠这两列无法识别。所有原始输入留文件摘要。源内选分数不用于替代外层测量。

阶段 3 的 CE/Mass 锁表中 `value=0.0` 是“不搜索强度”的标志；Mass 实际错类预算为 0.10×(1−1/K)，并非零剂量。阶段 3 检查原始源候选分数表按“<0.1 百分点、固定优先序、短步优先”得到的强度/周期与锁一致；确认每个最终 NPZ 的 completed/lock/strength/steps、来源签名、源折和验证人身份，复用锚点须与阶段 2 数组逐项相同。若启用校温，3,168 行（352×3 验证折×3 内种子）索引必须完整；允许同义配置共享同一真实训练文件。每项 `file` 限定在 `runs/performance/inner`，元信息必须表明训练折排除了外测折和对应验证折。每个外折×宽度×方法只在已锁定原始学生 OOF logits 上拟合正标量 T∈[.25,4]；库内人员等权、内种子等权。外测 argmax 或混淆矩阵不能因正温度改变。

阶段 4 按 `neural_stage4.py` 的逐阵列摘要、拟合来源、配对输入误差限、四个互斥的教师评分人组及其不含评分人的校温人组核验，每个源池应有四个留一和六个留二教师拟合。模型权重只检查文件存在；评分器不反序列化权重、不复训练教师。可运行 `neural_stage4.py verify` 执行训练器自身检查。同名阶段 2 锚点存在时阶段 5 再逐项比对 CE/LS10。未能比对或无法溯源不得描述为“已验证与阶段 2 完全一致”。

## 估计对象与输出

- 输出在 `runs/analysis/{fixed,performance,neural}/`，完整后原子发布；默认拒绝覆盖。每个宽度、固定周期独立成行。性能阶段的 `budget=selected` 对每个独立内选方法可能对应不同步数/强度，不能说是等实际剂量。保留 `audit.json`、输入 SHA-256 文件表、各源侧核验记录。
- `scores_person_seed.csv.gz` 为最细测量；`scores_person.csv.gz` 先平均同一人六个种子。对每人用库内固定 K 计算宏 F1（未出现且没被预测的原生类分母为零时记 0；本轮真实名册每人具备全部原生类）。库内人等权、整体库等权。人多或窗多不提高库权重。`levels.csv`、`levels_by_seed.csv` 为方法绝对水平。F1/准确率/Top-2 为百分数，Top-2 沿用“严格比分标签分数高的类不超过一项”，边界平分计入；Top-1 平分按首个原生类。NLL 为自然对数，Brier 对 K 类求和；10 箱最高置信度 ECE 对 [0,1] 等宽分箱，每人分别计算再平均。原始与源端校温后的评分分开，Brier/ECE/NLL 越低越好。
- 负迁移：平均种子后，相对 CE 的个人 F1 差小于 −1e−9 百分点算受损；下行缺口为 max(CE−方法,0) 对**所有**人平均（未受损者为 0），不是受损人群均值；受损人数列是实际人数。`pooled_confusion_counts.npz`、`pooled_confusion_F1_by_seed.csv` 先在同库同种子跨折合并窗口混淆矩阵再算宏 F1，单列，不与逐人 F1 混淆。不同库标签空间不强行合并。
- 成对表 `contrasts.csv`、`contrast_by_seed.csv`、`pooled_confusion_F1_contrasts.csv` 保留 Prior6−LS10（性能表对独立选参 LS）、Prior6−轮换均值、Prior6−Prior3、SFixed6−Prior6、SFixed3−Prior3、两者交互、实际存在的各基线。每种循环位移是独立训练，不平均 logits、不把它们当作更多人；`rotations.csv` 提供逐库全部位移、平均与范围。全库范围按各库全部合法位移的笛卡尔积，逐指标描述极值，不是可选方法或同编号实验。阶段 3 增补所有方法配对，均为描述性。
- 95% 区间为 **12,000 次**库内重抽配对人员，固定已拟合模型、折、训练种子和超参数，在每个抽样重复等权平均各库。正负人数指差值的符号，不代替指标的优劣方向。`omit_one_person.csv.gz`、`omit_one_library.csv` 分别保留每次留一对象后的整体效应，仍维持等库权重，不重训、不择有利结果。区间仅描述给定已训练模型的人员变动，不等于新库泛化区间、正式优效/非劣效检验或多重比较校正。
