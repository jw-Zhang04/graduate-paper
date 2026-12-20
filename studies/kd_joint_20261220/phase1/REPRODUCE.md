# 第一阶段复现与数据口径

[观察结果](README.md) · [训练前方案和补记](protocol.md) · [每人每类的录制清单](inputs.csv)

在仓库根目录使用 PowerShell。以下两条命令可按库从已存预测复算，不重新训练。最后一条重绘图。

```powershell
$py = '.\.venv\Scripts\python.exe'
$p = 'studies/kd_joint_20261220/phase1'
& $py -B "$p/analyze.py" USC
& $py -B "$p/analyze.py" MOT
& $py -B "$p/figure.py"
```

## 从原始录制开始

本地使用 Python 3.11.7、PyTorch 2.7.1+cu126 的 CPU 路径、NumPy 1.26.4、pandas 2.3.1、SciPy 1.11.4、scikit-learn 1.2.2。每个训练进程单线程。需 `data/USC-HAD.zip`、`data/MotionSense_A_DeviceMotion.zip`。原实验包的两份索引已随代码保存于 [USC_index.csv](USC_index.csv) 和 [MOT_index.csv](MOT_index.csv)。以下操作会重建对应结果文件。

```powershell
& $py -B "$p/inputs.py"
foreach ($ds in 'USC','MOT') {
    & $py -B "$p/train.py" $ds --workers 3
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $ds" }
    & $py -B "$p/stopping.py" $ds
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $ds" }
    & $py -B "$p/analyze.py" $ds
    if ($LASTEXITCODE -ne 0) { throw "Scoring failed for $ds" }
}
& $py -B "$p/figure.py"
```

- [inputs.py](inputs.py) 读取原始数据。USC-HAD 的 100 Hz 信号两两平均降至 50 Hz。MotionSense 以重力加用户加速度构成加速度，陀螺仪只作为附加教师输入。不能据此声称实测了关停传感器的效果。两库均核对人员、试次、标签、窗口和训练评价隔离。
- **MotionSense 口径变更。** 原始 1,440 个抽样窗包含每个动作最高编号试次的 329 窗，其中 16 个人×动作组合各只有一个评价窗。留出这些试次，保留其余 1,111 窗拟合。每段评价录制等距取至多 10 个窗，共 1,381 窗，其中 232 窗与原抽样位置相同。原拟合窗位置继承自跨试次等距抽样，间接受留出录制长度影响。当前教师和学生没有用评价波形拟合。旧包中 MotionSense 的 1,440 窗均参与轮换，不能直接比较两次差值来归因。
- **与旧包抽查。** 以旧训练池的第 0 折重建教师，MotionSense 的 240 窗概率一致。USC-HAD 的 230 窗分类相同，概率最大绝对差 0.0078125。环境版本存在差别，尚未确认偏差来源。本轮全部重新拟合，方法间共享同一批教师。当前计分代码在两库旧版 E、D 预测上重算了 F1、NLL、余弦与平方误差，均与旧包或独立复审记录相符，绝对差小于 10⁻⁹。

## 输出如何解读

[USC-HAD](results/USC/) 和 [MotionSense](results/MOT/) 目录结构相同。

| 文件 | 口径 |
|---|---|
| index.csv、teachers.csv | 本阶段以 eval 列区分评价录制。held 沿用原包。student_exclusions 列为外折或外折与内折，打分时再排除 scored_fold。空值表示给固定参考教师打分的用户折。 |
| inner.csv.gz、selection.csv | 内层逐外折 h、验证折 v、种子、方法、轮次的按人平均训练及验证指标，及各外折共同选轮。每个 h、v 对只训练一次，两种角色共用拟合结果。 |
| fit.csv.gz、learning.csv、late.csv | 外层重拟合训练曲线、汇总曲线、内层同一模型第 30 轮减 20 轮的变化。nll_diverged 是训练损失下降且验证损失升高的有向折对与种子占比。 |
| targets.npz、target_checks.csv | 外训练折的精确概率和 SU 供体位置。按 index 中非评价且不属于该折的行排序。检查类内目标差异、换分幅度与人数匹配。 |
| predictions.npz | logits 依次按排除折、种子、方法、共同选轮或第 30 轮、评价窗、类别排列。reference 为每个评价窗对应的留人教师温度 2 概率。 |
| per_arm.csv、per_arm.npz | 逐方法内层选轮及相应预测。若需重放，同次训练第 30 轮预测必须与主存档逐值一致。 |
| scores.csv.gz、levels.csv、effects.csv | 逐人预测指标、方法均值和配对差。selected 为主结果，30 为固定末轮，per_arm 为防过拟合补查。first、fresh 为前后三种子。transfer 等于未见人差值减见过人差值。 |
| composition.csv | 共同选轮下 E−H 的逐外折、逐种子训练 F1 差、未见人 F1 差和未见人余弦差。 |

[train.py](train.py) 生成训练与内部选轮记录。[stopping.py](stopping.py) 对需要的轮次做确定性重放。[analyze.py](analyze.py) 从逐窗预测重建统计，按每人的每个模型先计分，再做折内和种子平均。余弦对中心化后的全部窗口和类别向量铺平计算，平方误差按窗求向量平方距离再平均。NLL 越小越好。宏 F1 和余弦越大越好。
