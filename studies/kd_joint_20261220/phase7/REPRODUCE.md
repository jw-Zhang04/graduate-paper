# 复用算法与复算证据

[核心算法](subject_targets.py) · [推导与算例](METHOD.md) · [训练前方案](protocol.md) · [结果](README.md)

## 把算法接入现有训练器

在 phase7 目录中，只需 NumPy 即可运行下面的例子。

```python
import numpy as np
from subject_targets import project

q = np.array([[.60, .35, .05], [.60, .25, .15],
              [.60, .05, .35], [.60, .15, .25]])
p = project(q, y=[0, 0, 0, 0], person=[1, 1, 2, 2])
print(p)
```

实际使用时 q 是当前拟合池的交叉打分教师概率，已经按训练时的温度处理。每个内层、外层拟合池单独调用一次 project。现有损失直接读 p。无需额外神经网络、训练时在线决策或测试时的人员资料。不能在划分之前用全库估计列和。本项目每窗等权，若在损失中另给不同窗口权重，约束也要改为相同权重。

## 从预测和训练记录复算

从仓库根目录用 PowerShell 执行。需要前四阶段的基准预测、教师目标和本阶段结果文件，复算不需要原始波形。训练、验证及终点的脚本都用 CPU。执行后更新本阶段汇总表和图。

```powershell
$py = '.\.venv\Scripts\python.exe'
$g = 'studies/kd_joint_20261220/phase7'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($script in 'evidence.py','verify.py','figure.py') {
    & $py -B "$g/$script"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
```

要重训，在复算之前按[第四阶段说明](../phase4/REPRODUCE.md)备齐开发两库、REALDISP、PAMAP2 的原始文件与训练缓存。使用同一组环境变量。运行下列命令会覆盖本阶段相应训练记录和学生预测。

```powershell
& $py -B -u "$g/fit_projected.py"
```

## 数据与核对

- [训练脚本](fit_projected.py)沿用[第一阶段的学生和优化器](../phase1/train.py)。唯一新增的可选目标键是 P。每次拟合仍用种子确定批次与初始化。温度为 2，硬与软各一半，AdamW 学习率 0.003、权重衰减 0.01。7 个单线程工作进程。树教师按需重建并逐值核对已有目标，深度教师读取已保存的交叉打分。
- 内层按人留出，5、10、15、20、25、30 轮按验证人数组合验证 NLL，平分取最早轮。每对内折互为训练排除项，训练一次、两侧分别评分。外层保存三个学生的 30 轮结果及 P 的验证选轮结果。模型见过的录制和未见人的录制在训练结束或指定轮次的评估模式下前向，BN 统计固定。训练窗的评分是为了按同一口径计算目标差，不回流到训练或选轮。
- results/数据集/教师 目录的 target_checks.csv 记录每个训练池的约束误差和 KL 分解。inner.csv.gz、selection.csv、fit.csv.gz 分别为内层、选轮、外层记录。predictions.npz 的 fit_外折_种子 是按原始训练池顺序保存的 H、E、P 三个学生训练窗 logits。z_外折_种子 对应各自独立录制，USC-HAD 和 MotionSense 为所有人的测试录制，其他库只存当前被留出的人。early_外折_种子 只在 P 提前选轮时存在。
- [核算脚本](evidence.py)在同一权重、评估模式下对每窗等权，求完整目标与共享目标的损失差。训练过程按批次更新，不能将静态端点账目读成每一步实际动量或累计训练损失。为同时读出训练与评价结果，评估批量和原存档不同。H、E 核对原存档后，应用指标使用原有基准预测。P 用本次预测。固定 30 轮的 CE 直接取旧硬标签训练结果。
- [独立复核](verify.py)用 PyTorch 对完整目标和减去固定项后的有符号系数直接计算两套冻结学生之间的损失差，还用 scikit-learn 按人逐一种子重算 P 的未见人宏 F1。另核查例子中的封闭解、二分类退化、重复投影和组偏移性质。
- 同人独立录制的响应分数取原始 E−H 在训练人和真动作内的平均向量，乘以新录制上 E 或 P 相对 H 的平均 logit 改变量，先按动作、模型、种子，再按人等权。两种角色使用同一训练向量。评价标签只用于离线分组。未见人角色的训练阶段从未接触该用户的信息。

## 结果表

| 原始问题 | 数据 |
|---|---|
| 两个训练终点之间的损失差从何而来 | [每折与种子](results/objectives.csv) · [均值](results/objective_means.csv) |
| 固定偏好是否在新录制上重现 | [逐人逐种子](results/responses.csv) · [按角色汇总](results/response_means.csv) |
| 新算法能否改善未见人的分类 | [绝对值](results/levels.csv) · [配对差](results/summary.csv) · [逐人](results/people.csv) · [逐种子](results/seeds.csv) |
| 选轮和过拟合 | [后期曲线差及回放误差](results/late.csv) |
| 未压缩到均值的配对记录 | [各条件分数](results/scores.csv.gz) · [相对改判](results/paired.csv.gz) |

P−E、P−H、P−CE 都是新算法减对应基线。fixed 和 lost 是配对下纠正旧错和新增错误的次数，包含相同窗口的重复种子评价，不能直接当作独立样本或宏 F1 增量。人员等权、余弦定义、按人和共享种子重抽 20,000 次的描述区间沿用[第四阶段口径](../phase4/REPRODUCE.md)。
