# HARBox 实验复算

[实验结果](README.md) · [分人、训练与评估约定](protocol.md) · [附加的两类基准](comparators.md) · [数据来源](cohort.md)

以下命令均从仓库根目录启动，用项目 Python 环境。训练需要 CUDA。本次使用 RTX 4060 Laptop、PyTorch 2.7.1+cu126。脚本会写回相应结果表，独立重训建议用另一个副本，避免已有完成标记触发复用。

## 用现有表和决策复算

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$d = 'studies/kd_joint_20261220/harbox_20261222'
& $py -B "$d/analyze.py"
& $py -B "$d/additional/controls.py" report
& $py -B "$d/combined.py"
~~~

三条均不需要原始传感器和 GPU。第一条按[窗口清单](results/windows.csv.gz)、[内层记录](results/inner.csv.gz)、[学生逐人分数](results/scores.csv.gz)、[教师概率](results/teacher_outputs.npz)、[训练响应](results/response.csv)、[约束解](results/opponents.csv)和[外测判决](results/decisions.npz)重建主表。第二条复核附加对照的选步与各档外测判决。第三条做跨来源的描述性汇总。NLL 由完整模型分数算得，不能从类别判决还原。

- `fold0_9101_deepE50_600` 表示外折 0、学生种子 9101、深度教师完整软目标、权重 0.50、600 步。单个数组按清单过滤对应外折后原序。类别 0–4 依次为 Call、Hop、typing、Walk、Wave。树教师的前缀为 `tree`，硬标签写 `CE`。V、R0 至 R22、A、X 固定 0.50 和 600 步，不再加权重后缀。
- [分差](results/effects.csv)中的 `mechanism` 用固定 600 步，`application` 中的 `own` 是各自独立选步，`common` 是沿用 CE 的选择。量纲为宏 F1 或正确率百分点、原单位 NLL。R 先逐份算分，再求同人同种子内的均值。A 对目标求平均后只训练一次。
- [逐人逐动作表](results/events.csv.gz)中 fixed 是右错左对，harmed 是右对左错，swap 是两者都错且判为不同类。涉及 R 时三者取 23 次均值。按[已有的双顺序平均法](../independent_20261222/actions.py)，在每人每种子内将宏 F1 差按真实动作分摊，逐次核对五项之和等于总差。这个分摊在读出 HARBox 成绩前加到分析中，用于解释总差。窗次数按人和种子相加，分数按人和种子取平均。

[跨来源汇总](combined.py)在首轮外层训练开始后、读取分类成绩前加入，沿用[旧复核](../review_cae01d3/README.md)的同步原分组和同一批重抽权重。先逐人逐种子计算分差，再在各库内配对重抽人员和种子 25,000 次。每个库保留原预算，MotionSense 为 400、600、350、300 步，其他库均为 600 步。只合并原分组，不纳入换组和独立选步的成绩。

[汇总表](results/combined.csv)中 mean 及区间按库等权，person_mean 按人等权，before 为此前可用库，all 为加入 HARBox 后的可用库。matched 仅用 MotionSense、WISDM 和 HARBox，deep-tree 在同一人同一种子内计算两种教师带来的分差之差，再汇总。两个教师的目标构造所需缩放也会变化，不能把差值单独归到教师准确率。AICOS 仅有 E−P，同一来源换教师不增加独立人数。该表描述现有来源，不估计随机抽取新库时的效果。

## 恢复本机的训练输入

本次训练完成后的 649 份本地缓存已合并在仓库根下的 `archives/HARBox_20261223.tar.zst`，包括教师、训练输入、模型与留出分数，以及[原强度实验](../mechanism_20261222/full_strength/README.md)的分组缓存。归档与传感器原包只保存在本机。在没有同名缓存的副本根目录运行 `tar.exe -xf archives/HARBox_20261223.tar.zst` 即可恢复 `data/harbox_20261222/`。上面的统计复算不需要恢复缓存。

## 从源数据运行

按[来源与清点](cohort.md)放好 `data/HARBox.zip`。新副本应从空的 `data/harbox_20261222` 开始。首次独立训练还要留意 `additional/` 中已有的 inner 和 outer 分数会被复用，可在该目录只保留程序的副本运行。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$d = 'studies/kd_joint_20261220/harbox_20261222'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
foreach ($file in 'prepare','instructors','fit_harbox','collect','analyze') {
    & $py -B -u "$d/$file.py"
    if ($LASTEXITCODE -ne 0) { throw $file }
}
foreach ($mode in 'check','inner','outer','report') {
    & $py -B -u "$d/additional/controls.py" $mode
    if ($LASTEXITCODE -ne 0) { throw $mode }
}
& $py -B -u "$d/verify_response.py"
& $py -B "$d/cases.py"
& $py -B "$d/combined.py"
~~~

[数据准备](prepare.py)从源包生成清单与六轴数组。[教师训练](instructors.py)和[学生训练](fit_harbox.py)在本机数据目录缓存拟合，学生按每个折和种子的 JSON 标记续跑。[汇总](collect.py)先验证训练人员、留出人员、种子、各臂和选步，再从原分数产生精简表。[附加训练](additional/controls.py)复用原始教师概率和相同随机流，重训 E50 的 600 步预测作核对。[响应复核](verify_response.py)从权重重建预测，用原窗、人员与动作两次平均独立计算偏移，不调用训练时的投影程序。[两个案例](cases.py)读取本地六轴数组和完整外测分数，分别复核走路误报与概率损失。

X 的整数规划每格有 15 秒上限。[约束表](results/opponents.csv)给出求解状态、距离 D、界限、供者与原重排编号。限时下不同机器可能找到不同的可行解，用存下的配置和模型核对本次结果。主比较不依赖 X。
