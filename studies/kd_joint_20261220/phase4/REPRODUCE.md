# 第四阶段复现

[结果和解释](README.md) · [原三库训练前方案](protocol.md) · [PAMAP2 追加记录](../external/pamap2/hu_addendum.md) · [UCI 追加记录](../external/har_published/hu.md) · [首次复现失败后的诊断方案](uci_bn.md)

## 使用已存预测复算

在仓库根目录用 PowerShell 和本项目 Python 环境运行。只需 CPU。第一步读取原阶段与两项外部实验的预测，校验各视图的配对和选轮，然后写入本目录的结果表。第二步重绘图。

```powershell
$py = '.\.venv\Scripts\python.exe'
$p = 'studies/kd_joint_20261220/phase4'
& $py -B "$p/evaluate.py"
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
& $py -B "$p/figure.py"
```

- [逐人逐种子差值](results/pairs.csv)的每行均取后一个条件减前一个条件，列名 contrast 以被减数在前。n 是该人测试窗数。fixed 和 lost 分别为变对、变错的窗口数。两步的净正确数可相加，纠正和新增错误各自可能在中间状态反转，不可单独相加。
- [汇总](results/summary.csv)按受试者等权。F1 为固定类别集合的宏 F1 点数，accuracy 是人均准确率点数。NLL 是温度 1 的负对数似然。matched_conditional_cos 是去掉真类、按训练温度重新归一、在同人同动作内分别中心化后，展平该人的全部窗口与类别得到的余弦。rival_hit 为师生竞争类一致率，平分并列权重。
- 主比较用 30。selected 代表各自内层验证选轮。UCI 的 common 是共享原定 25 轮。UCI_BN 是同组模型的教师归一化诊断，单列，不重复计算数据集数。UCI 论文比较用全部窗准确率，见[原重建](../external/har_published/results/scores.csv)及[诊断](results/uci_bn/scores.csv)。
- lo、hi 是按人和学生种子同时配对重抽 20,000 次的中央 95% 范围。所有人使用同一组学生种子权重，固定已拟合的教师和人员切分。不同测试折的训练池重叠，不能当作独立重复。人数与种子数较少，不据此作等效或普遍性检验。
- [后期训练变化](results/late.csv)中 h 为外折编号，epoch 为内层验证 NLL 最低轮次，其他指标为 30 轮减 20 轮。reversal 代表训练 NLL 下降而验证 NLL 上升。每个库及教师目录的 checks.csv 记录排除人员折、训练窗数、组数、组均值最大误差。inner.csv.gz 和 fit.csv.gz 为训练记录。predictions.npz 按种子、选轮方式、测试窗、类别存 Hᵤ 的原始输出，测试顺序沿用对应基线。

## 重训

以下命令会更新本轮对应条件的输出。先保留或按原说明重建[开发两库](../phase2/REPRODUCE.md)、[REALDISP](../phase3/REPRODUCE.md)、[PAMAP2](../external/pamap2/README.md)和 [UCI HAR](../external/har_published/README.md) 的基线。三轴学生基于[原训练函数](../phase1/train.py)，把 Hᵤ 目标传给原样接收目标矩阵的 E 分支。每个外折先以原始目标重跑 9101 的 H，要求未见人 logits 与原预测逐值相同。REALDISP 从第三阶段保存的窗口读取，另三个库从本地原始数据包读取。UCI 重训需 CUDA。

```powershell
foreach ($ds in 'USC','MOT','REALDISP','PAMAP2') {
    & $py -B "$p/train_hu.py" $ds
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $ds" }
}
& $py -B "$p/uci_bn.py"
```

[教师 BN 诊断代码](uci_bn.py)保持原论文重建条件的学生训练完全不变，固定教师权重，依次更新各 BN 层的均值、方差。先从 17 人计算开发教师的统计量，计分 4 名内部验证者。正式重训用 21 人计算统计量，所有模型冻结后才计分 9 名测试者。[诊断曲线](results/uci_bn/diagnosis.csv) · [完整教师下的学生训练记录](results/uci_bn/curves.csv)。复现依赖相同的模型和数值环境，未放宽逐值核对。
