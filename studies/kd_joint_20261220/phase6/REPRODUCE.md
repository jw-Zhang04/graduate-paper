# 第六阶段复算和重训

[研究结果](README.md) · [原训练方案](protocol.md) · [事后竞争动作分解](rival_plan.md) · [补充随机干预方案](assignment_plan.md)

## 从本地存档复算

在仓库根目录用 PowerShell 和现有环境运行。复算使用第五阶段及以前的教师分数、训练记录与学生预测，以及本阶段的压缩存档。无需重新拟合模型。运行会写回本阶段的汇总文件。

```powershell
$py = '.\.venv\Scripts\python.exe'
$f = 'studies/kd_joint_20261220/phase6'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($script in 'study_results.py','rivals.py','assignment_results.py','figure.py') {
    & $py -B "$f/$script"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
```

## 从原始录制重训

需要[第一阶段原始数据包](../phase1/REPRODUCE.md)和前五阶段相应存档。先运行下列命令再复算。重训覆盖本阶段同名预测和训练记录。两个训练脚本按库串行，在库内分别用 7 和 4 个单线程 CPU 进程。教师与以往相同，树模型按原训练排除规则重建并比对，深度教师复用存档。verify.py 是对记录的选择做普通训练回放，不是另一次独立抽样。

```powershell
foreach ($script in 'intervene.py','assign.py','verify.py') {
    & $py -B "$f/$script"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
```

- [intervene.py](intervene.py) 沿用[第五阶段的教师准备](../phase5/fit.py)，学生结构与批次顺序对齐[原训练器](../phase1/train.py)。训练批的第一次前向正常更新一次 BN，候选探测仍用各自的训练批统计，但关闭累计。两个优化器从同一份 AdamW 状态出发。选 Hf 就恢复该候选的参数与状态，选 Hu 就保留另一套。Hu 轨迹逐值核对第五阶段存档，确保试探未改变普通训练。模型输出只在最终评价阶段读评价录制。内层 v≥0 另外排除 h 和 v，用 v 的开发录制诊断。
- [verify.py](verify.py) 从保存的选择重走每个库每位教师的第 0 折、种子 9101。只用一个标准 AdamW，逐步对所选目标做一次 backward 和 step。断言第 30 轮所有独立录制的 logits 与 Gate、Shuffle 存档逐值相同。另在第 1、15、30 轮首批验证损失差与梯度公式。
- [study_results.py](study_results.py) 复用[第五阶段口径](../phase5/REPRODUCE.md)计算每人宏 F1、NLL 和本人相对同伴的匹配度。每个测试人每种子对应一个未见模型和 5 或 6 个见过模型，先分别计分，再平均相同角色。第 30 轮的 H、Hf、Hu 直接读第五阶段原表。所有差均为左侧减右侧，宏 F1 按 0–100 计。按人和共享学生种子分别重抽 20,000 次，仅用于描述给定拟合池及教师下的波动。
- [rivals.py](rivals.py) 在第五阶段原始 logits 上按[第三阶段对称公式](../phase3/REPRODUCE.md)分摊第一名变化。先定竞争者的间隔分析与事后按实际错类分组分开。比例差小于 10⁻¹² 的按零处理。分项按人和种子逐一核对原始 Hu−Hf。
- [assign.py](assign.py) 调用原训练器的两个附加目标入口，分别喂互补的 A、B 软目标。每个外折、种子和库独立生成一个打分折与动作的硬币表，两位教师共用。-1 是禁止拟合的留出折。[assignment_results.py](assignment_results.py) 先在个人内对窗口和见过模型合并，按训练比例差符号分别求均值后做人等权汇总。描述区间同步重抽人和共享种子，重算分子与分母。没有把训练窗或模型步数当作独立人数。

## 输出索引

| 内容 | 文件 |
|---|---|
| 每步候选、实际选择与训练曲线 | results/库/教师 下的 steps.csv.gz、fit.csv.gz。v=−1 表示外层。Shuffle 仅记录所选分支，空白表示未计算候选，不是缺失训练。 |
| 原始 logits | 每组 predictions.npz 中 z_外折_种子 的轴为方法、独立录制窗口、类别。方法见 arms。Hu 参见第五阶段。 |
| 训练步诊断 | [分模型](results/model_steps.csv) · [分阶段](results/local.csv) · [选择次数](results/counts.csv)。block 为 0 表示全程，1–3 为三个十轮区段。 |
| 最终成绩 | [绝对值](results/absolute.csv) · [配对差与区间](results/summary.csv) · [逐人](results/people.csv) · [逐种子](results/seeds.csv) · [后期变化](results/late.csv) |
| 竞争动作 | [间隔与改判分解](results/rival_summary.csv) · [逐人](results/rival_people.csv) |
| 随机分配 | results/库/assignment.npz 中 bits_外折_种子 表示 A 用 Hu 记 1，B 反之。教师_外折_种子 对应 A、B 的 logits。[汇总](results/assignment_summary.csv) · [逐人](results/assignment_people.csv) · [逐种子](results/assignment_seeds.csv) |
