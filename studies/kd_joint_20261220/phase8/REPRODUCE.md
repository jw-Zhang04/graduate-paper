# 怎么复算和复用带竞争动作上限的投影

[研究报告](README.md) · [统一公式](FRAMEWORK.md) · [训练前方案](protocol.md)

## 只用 NumPy 构造新目标

在本目录运行这段例子。真实应用要先按人划分数据，使用各自拟合池的训练数据构造 E、H 和预判竞争者。H 的计算见[框架第一节](FRAMEWORK.md)。r 是三轴参考学生在排除当前人后，对该窗分数最高的错误动作。该定义用训练标签，推理时不需要标签或人员编号。

```python
import numpy as np
from protect import protect

e = np.array([[.6, .35, .05], [.6, .05, .35]])
h = np.array([[.6, .20, .20], [.6, .20, .20]])
q = protect(e, h, y=[0, 0], person=[1, 1], rival=[1, 2])
np.testing.assert_allclose(q, h)
```

输入为训练温度下的双精度正概率，E、H 逐行真类分数相同。Q 与 E 形状相同，可直接替换原软标签。按窗等权。若改成不同训练窗权重，列和约束也需同步修改。二分类或同人同动作仅一窗时，约束会固定为 H。

复核 b25eccd 后，P 和 Q 的常规缩放若在 1,000 次和 5,000 次内仍未达标，对有残差的组改用限步长的对数列乘子牛顿更新，最多追加 32 轮检查。只对自由单元构造雅可比。误差阈值不变，失败时报出残差。[慢收敛回归用例](../review_b25eccd/check_convergence.py)覆盖极端正概率与整组同列受限情形，未保证任意浮点输入都收敛。

## 用保存的预测复算

在仓库根目录用 PowerShell 执行。使用原有 CPU 虚拟环境。以下命令只写本目录的汇总表与图。前七阶段的训练索引、基准概率和预测须保留。无需再次读取传感器原始信号。

```powershell
$py = '.\.venv\Scripts\python.exe'
$dir = 'studies/kd_joint_20261220/phase8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($script in 'mechanisms.py','scores.py','recordings.py','verify.py','figure.py') {
    & $py -B "$dir/$script"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
```

单独运行 `verify.py --examples` 可检查手算例与独立优化器。SciPy 的 SLSQP 在线搜索中可能裁掉超出边界的试探值，程序同时检查求解成功和最终解与投影的最大绝对差。

## 从原始信号训练

先按[第七阶段](../phase7/REPRODUCE.md)备齐原始数据及基准档案，再用同一环境按下列顺序执行，最后运行上面的复算步骤。将覆盖本阶段对应模型记录，其他阶段保持不变。

```powershell
& $py -B -u "$dir/rivals.py"
if ($LASTEXITCODE -ne 0) { throw 'rivals.py' }
& $py -B -u "$dir/train_protected.py"
if ($LASTEXITCODE -ne 0) { throw 'train_protected.py' }
```

- [参考学生](rivals.py)按人交叉打分。设当前拟合池排除了外折 h，给其中人员折 j 打分的模型就同时排除 h 和 j。内层验证时还要多排除验证折 v。若排除集合一致，可以共用一个模型。只用硬标签，种子 9301，固定 30 轮。各库另有仅排除 h 的模型，为测试人提供**离线解释用**的竞争者，测试标签不参与投影或选轮。四库分别 7、6、6、6 折，合计 186 个参考模型，含 25 个仅用于评价的单折模型。
- [学生训练](train_protected.py)沿用[原训练器](../phase1/train.py)的三轴卷积网络、标准化、AdamW、每批顺序和混合损失。复用[第七阶段的拟合池](../phase7/fit_projected.py)和教师。程序在每个当前拟合池重新构造 H、P、Q。训练种子 9101、9102、9103、9201、9202、9203，PAMAP2 用前三个。内层每次排除两折，双向验证，按受试者数加权验证 NLL，在 5 到 30 轮、间隔 5 轮中选最低，平分取最早轮。
- [带上限的投影](protect.py)实现 Q 与错配 M。M 用相同拟合池内同人同动作的循环置换，种子、折和原有换分规则一致。传入的是其他窗口整行 E，非真类质量会按本窗 H 重新归一化，真类始终取本窗值。替换比例不会替换本窗的组总量或保护对象。M 只参加固定 30 轮的外层比较。
- [训练机制](mechanisms.py)在冻结的训练窗上测量。每个外折、种子分别计算去掉同人同动作均值的回归斜率。P 和 Q 都使用原始 P−H 的竞争者概率差作为自变量，预测量分别是 P−H、Q−H 的指定竞争间隔变化。训练窗只用于解释，不作为测试成绩。
- [未见人评分](scores.py)按人员索引拼接各自被留出时的预测。USC-HAD、MotionSense 仅评分独立录制，另两库使用按人留出的窗口。各方法都按全类别宏 F1 评分，缺失类按 0 计，保持第七阶段口径。逐组 95% 描述区间沿用原来按人和配对种子重抽 20,000 次的算法。跨库总体先在人内平均教师、种子，再对 61 人等权。
- [复核](verify.py)用 SLSQP 直接求小规模原始优化问题。另从原始输出、真实标签直接复算 Q、M 的逐人宏 F1 和负对数似然，核对训练记录、组内列和、指定竞争者上限和人群隔离。

## 结果索引

| 需要查什么 | 对应数据 |
|---|---|
| 训练池里的目标改变多少，多少组的竞争动作相同 | [training_targets.csv](results/training_targets.csv) |
| 控制同人同动作均值后，教师对指定动作的加分与间隔变化 | [slopes.csv](results/slopes.csv) |
| 参考学生和实际 H 学生是否面对同一竞争者 | [competitors.csv](results/competitors.csv) |
| 训练窗的指定间隔、最强对手间隔和净纠错 | [training_changes.csv](results/training_changes.csv) |
| 未见用户宏 F1、配对差和重抽区间 | [levels.csv](results/levels.csv) · [summary.csv](results/summary.csv) |
| 按人和种子 | [people.csv](results/people.csv) · [seeds.csv](results/seeds.csv) |
| USC-HAD 与 MotionSense 同人独立录制的事后定位 | [各次预测的评分](results/recordings.csv.gz) · [人内配对](results/recording_means.csv) · [脚本](recordings.py) |
| 每位受试者逐种子真实分数和改判 | [scores.csv.gz](results/scores.csv.gz) · [paired.csv.gz](results/paired.csv.gz) |
| 选轮及后期过拟合 | [late.csv](results/late.csv) |

每库的 pilots.npz 保存排除集合与对应参考学生预测。每库每位教师的 predictions.npz 中 fit_外折_种子 和 z_外折_种子 分别保存训练窗和评价录制上 Q、M 的最终 logits，early_外折_种子 仅在 Q 提前选轮时存在。constraints.csv 记录 Q、M 的列和误差、竞争者平均减分和相对 H 的总变差。target_checks.csv 是复用 P 时的核验。inner.csv.gz、selection.csv、fit.csv.gz 分别为内层验证、选轮和外层训练记录。

所有差值均为前者减后者。direct 是真类相对指定竞争者的间隔变化，gap 是最强非真类相对指定竞争者的分数差变化，actual 等于 direct 减 gap。beat 为胜过指定竞争者的净次数，blocked 为胜过它却仍被别的动作压过的净次数。hits 等于 beat 减 blocked，也等于 fixed 减 lost。计数包含种子和教师复用，不能直接当作独立样本或宏 F1。
