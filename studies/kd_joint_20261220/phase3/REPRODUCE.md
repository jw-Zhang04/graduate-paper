# REALDISP 独立验证复现

[实验结论](README.md) · [训练前方案](protocol.md) · [研究问题与两项贡献](../CONTRIBUTIONS.md)

## 用已保存的预测复算

从仓库根目录运行。以下命令更新汇总表、审查表和图。无需下载波形或重新训练。环境为 Windows、Python 3.11.7、NumPy 1.26.4、pandas 2.3.1、SciPy 1.11.4、scikit-learn 1.2.2、PyTorch 2.7.1+cu126、Matplotlib 3.8.0。训练在 CPU 上进行，每个进程一条计算线程。图中文字优先使用微软雅黑。

```powershell
$py = '.\.venv\Scripts\python.exe'
$p = 'studies/kd_joint_20261220/phase3'
foreach ($step in 'evaluate','verify','figure') {
    & $py -B "$p/$step.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $step" }
}
```

- [evaluate.py](evaluate.py) 检查种子、方法、同人同类换分、实际选轮、两条路径及分解加总。沿用[第一阶段计分](../phase1/analyze.py)与[第二阶段逐窗分解](../phase2/mechanism.py)。
- [verify.py](verify.py) 直接读预测与验证曲线。依验证人数展开折均值，复核 41 次深度教师和 72 次学生选择。用 scikit-learn 固定 33 类算宏 F1，用 log-softmax 算 NLL，用同类均值矩阵重新中心化后算余弦和平方误差。两教师下 CE、LS 共享预测，余弦分别对照各自教师。2,856 行含共享基线，实际有 2,448 组不同的人、种子、学生和评价时点组合，同一次训练的两个时点可以重合。
- [中心化平方误差分解](results/centered.csv)只列第 30 轮，每人先平均六个种子。去掉同人同类均值后，每窗的学生平方和加教师平方和减两倍内积，再取窗口平均。该表用于解释主表余弦与平方误差为何可能不同向，未参与选型。
- 教师输出和训练提示保存在每个教师目录的 `teachers.npz`，`reference` 按[窗口索引](results/index.csv)原序，`e_0_1` 等键按排除相应折之后的原序。学生 `predictions.npz` 的 logits 轴依次为种子、方法、选轮或固定 30 轮、窗口、类别。类别索引 y 为原标签减一。每个窗只存一次外折预测。

## 从波形开始

Banos, O., Toth, M. 与 Amft, O. (2012)，[REALDISP Activity Recognition Dataset](https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset)，[DOI](https://doi.org/10.24432/C5GP6D)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。下载 [UCI 原包](https://archive.ics.uci.edu/static/public/305/realdisp+activity+recognition+dataset.zip) 至 `data/REALDISP.zip`。数据包和可重建的浮点波形不随代码提交。重训会覆盖本阶段预测，建议在独立副本运行。沿用上文变量，依次运行下列命令，再运行上面的复算步骤。

```powershell
& $py -B "$p/windows.py"
if ($LASTEXITCODE -ne 0) { throw "Window selection failed" }
& $py -B "$p/references.py" --workers 4
if ($LASTEXITCODE -ne 0) { throw "Teacher fitting failed" }
& $py -B "$p/learn.py" tree --workers 4
if ($LASTEXITCODE -ne 0) { throw "Tree targets failed" }
& $py -B "$p/learn.py" deep --workers 5
if ($LASTEXITCODE -ne 0) { throw "Deep targets failed" }
```

1. [切窗](windows.py)只读 17 份 `subject*_ideal.log`。第 1、2 列合成微秒，第 94–99 列取第 8 块加速度和角速度（[位置标注冲突](placement/README.md)），第 120 列为动作。每窗 100 行。每段从首行起切，跨段同一动作的合格窗口按文件顺序合并，再均匀取至多四个。索引 start 从零起，原始行顺序可区分重复时间戳。[录制核对](results/recordings.csv) · [每人每类覆盖](results/coverage.csv)
2. [交叉拟合](references.py)按人排除。外折 h 只用于评价。内层再排除 v 选轮。给训练人 j 生成分数时同时排除 j 所在的折，深度教师在剩余折中再留人选轮。树教师拟合 41 次，六轴残差教师拟合 56 次。树用每窗 64 个统计量，深度教师的陀螺仪尺度仅从当前拟合池估计。每个教师使用同一初始化种子 7201。[树教师评分清单](results/tree/teachers.csv) · [深度教师选轮](results/deep/teacher_stops.csv)
3. [学生拟合](learn.py)沿用[三轴卷积网络和训练循环](../phase1/train.py)。两折留出时同一模型可以分别在两折计分，用作 h、v 互换的两次验证。每个内层拟合池及种子下有树教师五种目标、深度教师五种目标、一次硬标签、三种标签平滑。15 对折 × 6 种子 × 14 个条件共 1,260 次。外层每折只重训选中的平滑强度，共 6 折 × 6 种子 × 12 个条件即 432 次。每次保留 30 轮，按内层验证 NLL 选择的检查点另存。两种教师使用相同的换分供体。
4. 所有蒸馏条件共享同类平均软向量。Rb 用[第二阶段的行列平衡](../phase2/reverse.py)固定真类概率，保留同一真类内其余类别两两对数比的跨窗差异。最高竞争类别可能改变。[树教师目标检查](results/tree/targets.csv) · [深度教师目标检查](results/deep/targets.csv)

**复用代码的回归检查。** 为整人留出增加入口，保留前两阶段独立评价试次的默认行为。以 USC-HAD 外折 0、种子 9101 重训 CE 与 E，两个保存时点的输出与第一阶段归档逐项相同。另按验证人数复算两库共 104 组深度教师选轮，结果与第二阶段一致。没有重训全部历史模型。

## 如何读结果表

[各方法水平](results/levels.csv)与[配对差值](results/effects.csv)先按人内种子取平均，再对人等权。`endpoint=30` 是主比较，`selected` 为每折每个方法独立选轮。NLL 用原始学生 logits，教师参考从温度 2 的 q 用 2 log q 还原。模仿指标用温度 2，在每个人每个真类内分别去均值，再把该人的窗口与类别展平算余弦。描述区间固定模型和划分，对 17 人作 20,000 次配对重抽。不能把折、种子和重复窗口当作独立人次。

[改判表](results/changes.csv)的 n 按窗口与种子的组合统计。rate、余弦和 F1 贡献按人等权。真类方向与其正交补共用完整余弦的分母。按改判分组与按类别方向划分，是对同一增量的不同拆法。

**补充核算。** 训练已开始、外折计分前补充宏 F1 分解，使改判能与主指标直接核对。它不改变判读规则。对每人、种子、类别，记 B 为 D 或 H，N 为真实数加预测数，F 为 0–1 的类别 F1。下式的平均值取 B 与 E 两端的算术平均，差值取 E 减 B。由两端均满足 F × N = 2TP，得到

```text
ΔF = (2 ΔTP − 平均 F × Δ预测数) / 平均 N
```

两端分母都为零时记零。按每次改判给相应类别分配 ΔTP 和 Δ预测数，除以 33 再乘 100。改判分为纠正、新增错误、两次都错但换类。第一名不变贡献零。三项之和精确还原此人的宏 F1 点差。它是对称的端点分摊，只解释得分如何构成，不推断训练因果。
