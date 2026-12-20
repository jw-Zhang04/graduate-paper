# 第二阶段复现与计分说明

[研究结果](README.md) · [训练前方案](protocol.md) · [第一阶段数据准备与运行环境](../phase1/REPRODUCE.md)

## 从本地结果复算

在仓库根目录运行以下 PowerShell。计分只依赖本地结果与代码。树教师和硬标签学生沿用第一阶段的拟合结果。

```powershell
$py = '.\.venv\Scripts\python.exe'
$p = 'studies/kd_joint_20261220/phase2'
foreach ($ds in 'USC','MOT') {
    & $py -B "$p/mechanism.py" $ds
    if ($LASTEXITCODE -ne 0) { throw "Scoring failed for $ds" }
}
& $py -B "$p/figure.py"
```

## 从波形重训深度教师与学生

需要第一阶段的索引、原始数据和同一 Python 环境。以下操作会更新第二阶段对应的教师和学生结果，完成后运行上面的计分与绘图命令。四进程 CPU，每进程一线程。

```powershell
$py = '.\.venv\Scripts\python.exe'
$p = 'studies/kd_joint_20261220/phase2'
foreach ($ds in 'USC','MOT') {
    & $py -B "$p/teacher.py" $ds --workers 4
    if ($LASTEXITCODE -ne 0) { throw "Teacher fit failed for $ds" }
    & $py -B "$p/students.py" $ds --workers 4
    if ($LASTEXITCODE -ne 0) { throw "Student fit failed for $ds" }
}
```

## 数据与配对

- USC-HAD 有 14 人、7 折、12 类，990 个拟合窗、660 个评价窗。MotionSense 有 24 人、6 折、6 类，1,111 个拟合窗、1,381 个评价窗。两库每窗 2 秒。复用[第一阶段读取程序](../phase1/inputs.py)并逐行核对索引。外层只评价从未参与教师或学生拟合与选轮的用户，拟合和评价录制始终隔离。MotionSense 继承抽窗位置对评价录制长度的间接依赖，详见第一阶段说明。
- [教师](teacher.py)的排除集合 S 至少含外折 h。评价参考教师排除 h。生成外层学生的训练目标时还排除该窗人员折 j。内层学生验证时再排除验证折。每个 S 的教师在 S 之外再轮流留出一折 v，用排除 S∪{v} 的模型在 v 上计分，按验证人平均 NLL 选轮。S 外全体训练人的预测模型再按这个轮次取值。三个层次在学习表里分别记为 teacher_1、teacher_2、teacher_3。第四层模型只为第三层验证。训练前设定单个教师种子 7201。
- [学生](students.py)直接复用[第一阶段训练循环](../phase1/train.py)。只用三轴加速度，六个种子为 9101–9103、9201–9203。相同折、种子共享初始化和批次顺序。D、H、E 在各折内用共同验证 NLL 选轮。每个验证折人数相同。两个教师、两个库的所有共同轮次都选到 30。另存每种方法各自的验证选轮。硬标签基线只使用自身选轮和固定末轮。
- 第一阶段主表用五种方法共同选轮，USC-HAD 外折 0、5 选了 25 轮，其余 30。本阶段从同一批树教师实验里只取 D、H、E，两个外折也改为 30。所以 USC-HAD 树教师 E−H 从原表 −0.69 变成 −1.37。MotionSense 的共同轮次和结果不变。两种结果须注明选轮口径。

## 核验和文件

- 两库新增 98 + 56 次教师拟合，得到 63 + 41 组选轮。选轮子模型的训练和验证曲线存入 `teacher_inner.csv.gz`，另存 `teacher_fit.csv`、`teacher_stops.csv` 和 `teachers.npz`。同一排除集合只拟合一次。新学生拟合共 648 个内层、234 个外层，补回分方法轮次另重放 24 + 18 个。重放的第 30 轮未见人预测逐值一致。共同轮次恰与固定末轮重合，不能当作两份独立证据。
- `predictions.npz` 按种子、方法、轮次口径、未见人窗口、类别存 logits。按人计算全类别宏 F1，缺失且未预测类记 0。NLL 和分差用原始 logits 对应的概率。参考教师的概率从温度 2 还原，树概率沿用第一阶段的 10⁻⁹ 下限。每个人的参考教师在各学生之间固定。两类教师的绝对余弦值不直接互比。
- [计分](mechanism.py)使用温度 2。对每人每真类的向量逐列去均值。若窗口的中心化向量为 x，真类为 y，共 K 类，则真类分量在 y 上为 xᵧ，在其余位置为 −xᵧ/(K−1)。余下向量在真类上为零，其他位置之和为零，故两分量正交。学生与参考教师的对应分量分别点乘，都除以该人该种子的两个完整矩阵的范数之积。再将 E 与 H 的贡献相减。按类别分解和按翻转分组分别核对能加回总差。
- `changes.csv` 的 rate 与余弦贡献按人等权。n、教师判断次数及分差均值按组内窗口与种子统计。p_true、p_rival、margin 均为 E−H，分差指真类概率减去最大非真类概率。h_margin、e_margin 为各自原值。逐人差见 `people.csv`。每人的六个种子先平均，20,000 次配对重抽区间固定当前模型和分折，未计重新训练或更换人群的方差。
- `inner.csv.gz`、`fit.csv.gz` 保存深度教师下学生的内层和外层训练指标。`late.csv` 的学生以外折、教师以排除集合汇总，`validation_groups.csv` 按被留出的验证折汇总。后者的 reversals 为训练 NLL 降且验证 NLL 升的配对次数，pairs 为总次数，不能当作人数。
- 独立复核覆盖两库的教师排除、回填顺序、104 组选轮和 4,104 条未见人评分。离线复算另与第一阶段同一批树教师学生的第 30 轮逐人指标核对。三个轮次口径存在重复，每库的独立评价单位仍为 14 和 24 人。
