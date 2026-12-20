# 复算与重训

[结论](README.md) · [训练前写下的方案](protocol.md) · [原第七阶段](../phase7/REPRODUCE.md) · [原第八阶段](../phase8/REPRODUCE.md)

## 来源与版本

审查对象为 b25eccd 的轻量惯性蒸馏线。本地原件放在仓库根目录下的 archives/KD_Independent_Review_b25eccd，包含 review.txt、review.zip 和六个外来脚本。该归档只保留在本机。审阅脚本后，先于求解器修复逐一在原版上执行，输出独立保存在 replay 子目录。11 张 CSV 和附件同名表的列、形状、非数值项一致，数值最大绝对差小于 $2\times10^{-15}$。此处比较程序输出，原脚本检查的模型数值误差另计。本轮复算和新增训练均由 Codex 在本机执行，未计作学生独立复现。

- effects.py、sensitivity.py 生成双因素表、重抽区间和个体影响。verify.py 从已保存的输出复核六方案 4,068 条逐人逐种子记录、冻结损失、目标代价和竞争间隔。
- check_full.py 复核 2,034 条第四阶段固定终点配对并计算 Brier 分数。check_phase6.py 核对 4,896 条评价及竞争者重配。check_math.py 检验两个推论反例和原版迭代上限。
- 本目录中的程序独立于附件执行，不要求下载或导入外来脚本。区间涉及的种子抽法、Brier 和第六阶段重配数值使用本地重放的附件结果，其余主比较可从项目文件直接复算。旧阶段未整体重新训练。

## 从已有结果复算

在仓库根目录用 PowerShell 运行。保留已有各阶段的索引、训练目标和预测文件。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$dir = 'studies/kd_joint_20261220/review_b25eccd'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($script in 'check_convergence.py','recheck.py','score_groups.py','figure.py') {
    & $py -B "$dir/$script"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
~~~

| 程序 | 输入和核验 |
|---|---|
| [check_convergence.py](check_convergence.py) | 极端正概率例。检查组总量、真类、对数比与上限。补充检查整列固定的情形。 |
| [recheck.py](recheck.py) | 第四和第七阶段按库、教师、人、种子和终点逐一对齐。重算四格效应、冻结模型的随机组期望和 44 个拟合池的 KL 分解。costs.csv 中 u、f 分别指按人、按打分折共享的目标，F 指打分折投影。 |
| [score_groups.py](score_groups.py) | 从原 H、E、P 及新 F、R、T 的预测重算逐人结果。确认分组与种子一致，原三个方案的 F1、准确率、NLL 和余弦与第七阶段一致。先在每人每种子内平均多个可用模型，再作配对重抽。 |
| [figure.py](figure.py) | 读三个汇总表生成 PNG 和 PDF，使用 Microsoft YaHei。 |

求解器修复后，对原有文件可重构的 P、Q 各 110 池及 M 的 246 个目标逐值对照原版，相同。包括 44 个外层与 66 个已保存教师目标的内层池。未为检查重建另外 51 个内层树教师池。第八阶段 verify.py 的独立优化器、1,356 对未见人 F1/NLL 和 492 条训练核验均通过。

## 重训新增的三个对照

需要前三库原始输入和第七阶段的交叉打分目标。沿用上方环境变量。以下命令重写本目录 results 下六个实验子目录的训练记录与预测。随后再运行 score_groups.py 和 figure.py。

~~~powershell
& $py -B "$dir/group_test.py"
~~~

[group_test.py](group_test.py) 使用原轻量 CNN、AdamW、批次顺序和 30 轮预算。每个外折按原方案排除测试人。树教师与深度教师共用六个学生种子对应的置换。按外折独立构造共享比例与投影。每组只复放第一折第一个种子的 P 来检查训练重现性，其余 P 使用既有预测。固定终点在训练前确定，无新增内层选轮，未用测试成绩筛选种子或混合系数。训练 NLL 继续下降本身不能排除过拟合。

- 每个库和教师的 changes.csv 保存组变动次数、每池混合系数、目标 KL、总变差及熵。fit.csv.gz 为训练轨迹。predictions.npz 包含 F、R、T 的预测和分组。比较时按种子及外折与第七阶段的 H、E、P 对齐。
- f1.csv 使用 55 人。response.csv 取两库 38 人熟悉模型的独立录制。unseen.csv 对同一录制换用未见人的模型。paired.csv 报告前者减后者。后两项为查看熟悉模型结果后的分析。对应的 settings 表按库和教师拆分。
- 复录方向仅用于离线测量。未见人员的训练、软标签和超参数选择均未使用本人的方向。重抽区间未包括重新划分数据和重新抽取教师的波动。
