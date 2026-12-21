# 复算与结果索引

[研究结论](README.md) · [假设与追加顺序](protocol.md) · [公式和论文来源](evidence.md)

## 样本、训练与评分

- MotionSense 使用[同一批三轴输入和完整录制](../../base_ce/compact/README.md)，按人四折。每折 18 人训练、6 人留出。每个被留出的人有两批评分，原索引 1,381 窗，另 216 段录制 10,709 窗。原索引所在录制的另外 1,862 窗不计入两表。训练人使用全部有效窗。原读点沿用内层 CE 的 400、600、350、300 步。
- [WISDM 507 原始说明](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset)有 51 人、18 种活动和手机与手表两种设备。实验只取手机五类。按本地 activity_key.txt，A–E 为走、慢跑、楼梯、坐、站。1609、1616 无 B，1642 无 C，未纳入。1629 每段有精确副本，两流分别去掉 17,864 和 17,845 行。纳入的 240 段加速度相邻点间隔的段内中位数范围为 19.744 至 50.354 毫秒。按两流重叠时段从起点截每个完整的两秒区间，窗内统一插值至 100 点。不补齐首尾不足一窗的片段。1639 行走记录有三窗未通过覆盖检查。共 21,357 窗，按人四折，36 人训练、12 人留出。用固定 600 步作主读点，以接近 MotionSense 的遍历次数。[原始记录审计](results/WISDM/recordings.csv) · [窗口和折](results/WISDM/index.csv.gz)
- 两库分别拟合。学生只接收三轴加速度，网络内部另派生向量模与相邻差分模。每折训练目标 E 来自六轴 ExtraTrees，对每个被打分的训练人排除外折与该人所在折，教师用 12 或 24 人。两库的外折参考教师各用 18 或 36 人，独立打分只作评价。共同错误指标用的是前面三个实际打分模型对外折的预测。它们共享部分训练人，不是三次独立实验。训练目标和参考概率以温度 2 平滑。手工特征、树参数和排除表生成见[原实现](../run.py)。
- 各折六个种子 9101–9103、9201–9203。同一个随机输入序列由原宽网络逐步回放，宽度内初值、增强及 dropout 一致。跨宽度只保证输入完全一致。AdamW 初始学习率 0.003、权重衰减 0.01，600 步余弦退火至 0.0003，之后固定。批大小 96。训练窗权重为该人该动作窗数的倒数，每批再归一。非真类共享表按整折人员与动作平衡，不能声称每个随机批次也精确平衡。增强只在窗内做，一次常量旋转和轻微时间重采样。
- 主评分按每人对全部类别求宏 F1，满分 100，再平均种子和人员。NLL 取原始温度 1、自然对数，同人各窗等权。KL 为教师到学生、两端温度 2，先在每人每类内平均，再等权。binary 是真类及其他类两项 KL，residual 是由教师非真类总质量加权的条件 KL。excess 只对使用单一混合目标的训练原窗计算。置信区间为固定人员分折和拟合结果下 20,000 次人员配对重抽的百分位数，不包括重新分折或再训练的不确定性。没有按独立样本计入六个种子，也没有把各库窗数混合计算。
- 训练数据存在跨外折复用，每人在三折中承担过训练角色，不能将折数或训练窗数作为独立用户数。训练 F1 与留人 F1 的差距包括人群分布与录制差异。检查过拟合要结合相同模型延长到 900 步后的测试 F1 与 NLL。两个终点是预先固定的观察位置，测试分数没有用于替换停止步。

## 本地文件

表内链接先列 MotionSense，再列 WISDM。按人记录在同级目录的压缩 CSV 内，全部温度和权重由方案限定。

| 要复算的问题 | MotionSense | WISDM |
|---|---|---|
| 同宽度绝对成绩及训练拟合 | [levels](results/levels.csv) · [逐人](results/scores.csv.gz) | [levels](results/WISDM/levels.csv) · [逐人](results/WISDM/scores.csv.gz) |
| 宽度、时长、监督权重及交互 | [contrasts](results/contrasts.csv) | [contrasts](results/WISDM/contrasts.csv) |
| 同一人是否更接近教师且 F1 降低 | [people](results/people.csv) | [people](results/WISDM/people.csv) |
| 混合下界及冲突 | [optima](results/optima.csv) | [optima](results/WISDM/optima.csv) |
| 动作净纠错与基线变化 | [动作](results/actions.csv) · [窗口拆分](results/width_accounting.csv) | [动作](results/WISDM/actions.csv) · [窗口拆分](results/WISDM/width_accounting.csv) |
| 重拟合与特征序列回放 | [冻结](results/probe_effects.csv) · [序列](results/stream_effects.csv) | [冻结](results/WISDM/probe_effects.csv) · [序列](results/WISDM/stream_effects.csv) |
| 整网条件与配对差 | [原分](results/routes.csv) · [差值](results/route_effects.csv) | [原分](results/WISDM/routes.csv) · [差值](results/WISDM/route_effects.csv) |
| 共同错误及 PSD 自动边界 | [分组](results/votes.csv) · [边界](results/psd.csv) | [分组](results/WISDM/votes.csv) · [边界](results/WISDM/psd.csv) |
| 同步增强与低权重 | [原分](results/recipes.csv) · [差值](results/recipe_effects.csv) | [原分](results/WISDM/recipes.csv) · [差值](results/WISDM/recipe_effects.csv) |

宽度 small、base、wide 依次为半宽、原宽、双宽。common 为主读点，late 为 900 步。E50 表示 EE、H50 表示 HH，字母分别指定编码器及头部，25 和 50 为百分数。名称中的 S 前缀表示教师重算同步增强输入，缺省为原窗。LS10 使用固定的 0.1 标签平滑。PSD 的四个梯度信噪比差从卷积第一段到分类头排列。recipe_effects 中 sync 为同步减原窗，weight 为 50% 减 25%，diagonal 是 EE−HH。分类方向和相似性方向见[公式](evidence.md)。

## 从仓库根目录运行

使用本机共享 Python 环境的 CPU 确定性训练，原始包为 data/MotionSense_A_DeviceMotion.zip 与 data/WISDM_507.zip。依赖已有的[MotionSense 主实验](../README.md)和[原因素实验](../factors/README.md)的权重、教师、窗口及评分文件。下列第一组只读逐窗决策和模型，重建主要统计表与图。第二组将重写本目录相应实验结果。

```powershell
$dir = "studies/kd_joint_20261220/motion_kd/capacity"
$py = ".\.venv\Scripts\python.exe"
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
& $py -B "$dir/objective.py"
foreach ($ds in "MOT","WISDM") {
    foreach ($script in "effects","ledger","transfer","boundary") {
        & $py -B "$dir/$script.py" $ds
        if ($LASTEXITCODE) { throw $script }
    }
}
& $py -B "$dir/verify.py"
& $py -B "$dir/figure.py"
```

```powershell
& $py -B -u "$dir/train_width.py"
if ($LASTEXITCODE) { throw "MotionSense" }
& $py -B -u "$dir/wisdm.py"
if ($LASTEXITCODE) { throw "WISDM" }
foreach ($ds in "MOT","WISDM") {
    foreach ($script in "score_width","probe","stream","route","recipe") {
        & $py -B -u "$dir/$script.py" $ds
        if ($LASTEXITCODE) { throw $script }
    }
    & $py -B -u "$dir/route.py" $ds --psd
    if ($LASTEXITCODE) { throw "PSD" }
    foreach ($mode in "--routed","--recipe") {
        & $py -B -u "$dir/score_width.py" $ds $mode
        if ($LASTEXITCODE) { throw $mode }
    }
}
# 重新执行第一组统计和复核命令
```

## 复现中发现的问题

MotionSense 三轴原始值与六轴中取前三轴逐值相同，但数组步幅分别为 (1200,12,4) 与 (2400,4,400) 字节。用后者直接归一化，浮点求和次序改变，2,621 窗与原输入有差，最大 $9.54\times 10^{-7}$。这种差异会在反复更新后改变权重。追加同步实验的第一版因旧权重断言中止。复算显示两种实现只要使用同一布局便得到完全相同的新权重。修正后保留三轴连续数组给学生，六轴给教师，失败批次的中间文件由完整重跑替换。WISDM 两种布局得到的归一化输入逐值相同。不要放宽权重断言来绕过此问题。
