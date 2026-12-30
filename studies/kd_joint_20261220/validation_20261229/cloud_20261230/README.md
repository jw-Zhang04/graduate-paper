# 三轴轻量 HAR 的教师信息审查

2026 年 12 月 30 日。建议先打开 report.pdf。report.html 是内容相同的离线版，图由代码生成。完整明细在 results 中。主要结论只针对本次开发研究。报告使用 [GitHub f41de097](https://github.com/jw-Zhang04/graduate-paper/tree/f41de0972451281b56252a378e19c01a8b932f59/studies/kd_joint_20261220/validation_20261229) 作为当前项目快照。未回传 GitHub。

## 范围

四库结论使用原仓库的代码与汇总表进行审查，没有重算原始逐窗成绩。新增实验沿用两库旧版 600 步 CPU 研究流程，对应 [历史归档](https://github.com/jw-Zhang04/graduate-paper/tree/09ee5c70591d6eecdbe975f1d6202f48ea5dca13/studies/kd_joint_20261220)。主库 MotionSense 24 人，UCI HAR 只用已开发的 17 人，分别有 10,709 与 5,902 个留出窗。没有把两个版本合并成同一批试验。没有读取 InclusiveHAR 或 UCI 官方测试分区。

- 61 组宽度和方法组合中，53 组是这次的新输出。每组两库、四个人员外折、两枚种子，共 848 份留出输出，4,346 行人次成绩。816 次学生训练调用中，32 次为尾段权重重复原终点轨迹。另有 32 个只刷新批归一化的对照。不能按输出数推断独立样本量。汇总表含 656 行旧参照，共 5,002 行。
- 同一条训练流的多方法共享随机源，统一在 600 步后评分。plan.txt 记录本轮的初始设计和追加顺序，属于开发实验笔记。平均熵匹配、全相位、归一化和中心互换为看过对应结果后新增的检验。后续在同一批人上确认不能视为独立外验。
- 旧表 ref/anchors.csv 仅含同版本 CE、LS10、T3D、T6D 的必要参照。ref/priors.csv 来源为前次交付 HAR_Transfer_09ee5c70_20261229.zip 中训练侧逐折中心。实际训练使用 T3、T6 两列来源。为比较端点，R33、R66 从归一化先验重建。旧 T3D、T6D 的细微差异已保留，不能拿两个版本中较好的一次作对照。
- 代码和明细不含原始传感器样本、模型权重、原附件或本地仓库副本。仅保留重算需要的预测、评分行索引、真类与匿名数据集编号。留出 logits 在两个压缩数组中，动态序列头只保存按人的诊断成绩，未保存原始角速度和预测时间序列。

## 无需原始数据的完整性核查

在压缩包根目录运行。前两条只需要 Python、NumPy、pandas、SciPy。report.py 另需 WeasyPrint 和中文字体。建议在副本上运行，汇总表将被重写。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python code/tables.py
python code/verify.py
python code/report.py
```

- tables.py 从 results/by_run 和 ref 生成所有汇总、配对表与 10,000 次等库人员重抽区间。verify.py 重新读取本轮逐窗 logits，校验所有新增 F1、准确率、Top-2、NLL、分动作 F1 及矩阵恒等式，生成纠正、破坏与 NLL 分组表。报告中的部分说明文字和历史值按本版本写定，换数据时需要重写说明。
- results/levels.csv、subjects.csv、by_seed.csv、by_fold.csv 对应平均、人、种子与折。contrasts.csv 的差值为左减右，positive、seeds、folds 统计有利方向，NLL 以负差为有利。contrast_subject、contrast_seed、contrast_fold 给出每个差值。所有区间以固定模型和已选训练方案为条件。
- results/flips.csv 及 flips_means.csv 使用同人全部窗口作分母，双方同对、双方同错、改对、改错四项对 NLL 的贡献可加。fix_pct 与 break_pct 的差为准确率变化。same_top1_nll 允许双方都选错但首选一致。储存的 H×种子×数据集逐窗标签顺序在 design 目录的 eval.npz 结尾文件中。
- results/detail 保存 816 份轨迹，每 50 步给出平均训练损失。时间辅助训练还提供 CE 和辅助误差，混合为 CE + 0.05 × aux。EndBN 共用原始轨迹。by_run 的秒数随并行负载而变，不能当成设备延迟。
- results/design、entropy、trace、null、replicas、swap、scale 分别是错类矩阵与数值约束、配平熵、时序目标、全相位对照、可靠性分数与目标差值、中心互换、常数归一化记录。目录中均值表按数据集平均各流，h 和 seed 的均值列无推断含义。正式组内均值按训练损失权重计算。
- logits 数组键的格式为 数据集_外折_种子_宽度_方法。MOT 类序为下楼、上楼、步行、慢跑、站、坐。UCI 类序为步行、上楼、下楼、坐、站、卧。原始标签从零开始。
- score 侧没有拟合温度。raw NLL 可以受尺度影响，不能单独证明校准性。为测试迁移仍需在仓库使用内层人员拟合的校温评估。

## 方法标记

| 键 | 训练条件 |
|---|---|
| Rxy | x 控制关联，y 控制加权目标列总量。0 代表 LS，3 代表三轴，6 代表六轴。R00 在表中用 LS10 |
| E33、E36 | 以三轴核幂变换后配平指定列总量和对应六轴平均条件熵。E33 仍借用一个六轴数，E36 还用了六轴列量 |
| Sync、Shift、Phase、Other、Acc | 真实时序、非零循环位移、全相位、同人同动作错窗、仅加速度差分，各自与 R66 联训 |
| EndBN、Tail | 终点刷新批统计、最后 200 次更新取平均再相同刷新 |
| Body 前缀 | 学生换用身体加速度，教师及先验不变 |
| Global 前缀 | 从对应训练折估计一个 RMS 常数，替换逐窗 RMS。BodyGlobal 同时改变两项 |
| SF | 按评分折、真类、信号簇限制平均目标的逐窗监督。使用旧两库教师和自写双重投影实现 |
| TreeVar、TreeUniform | 四个子森林方差收缩和匹配完整目标 RMS 的常数收缩 |
| PersonRep、Uniform | 两组不同人员教师的组级一致度收缩和等 RMS 常数收缩 |
| TreeCenter、UniformShift | 分别把 TreeVar 组均值换回原先验、把 TreeUniform 组均值换为 TreeVar 的组均值。完整目标投影，允许窗级真类质量变化 |

## 迁入原四库协议

code/transfer.py 中的 cross_prior 调用 factors.py 和 entropy_math.py，仅依赖 NumPy 与 SciPy。它支持 5 类和 6 类。用当前外折训练流生成输入，保留原协议的个体和类别权重。不能把本包 600 步中心直接搬进四库。示例写在模型训练前的目标构造处。局部变量 y、w、prior3 和 prior6 均来自同一批次顺序。实际返回字典除了下列四项还有九宫格其余项。端点应先与已有目标核对。

```python
from transfer import cross_prior
q, checks = cross_prior(y, w, prior3, prior6, eps=0.10)
for k in ("R63", "R36", "E33", "E36"):
    print(k, q[k].shape if k in q else "infeasible")
```

这里 y 为按训练出现顺序展开的零基整数标签，w 为每次出现的正训练权重。prior3、prior6 是两种已展开的完整 Prior 概率，必须来自同一外层训练人员池且真类质量和 epsilon 相同。第一项研究优先保持原小模型和 1200 步。若某流的平均条件熵不可达，保留失败标记，不能事后截断并声称匹配成功。适配器已做合成检查，未在本地四库 GPU 环境联调。

## 从头运行新实验

先建空目录仅复制本包 code 和 ref 两个目录。不要直接在现成评分文件上重训，已有同名分片会跳过。设置 HAR_REPO 为本地 graduate-paper 仓库根。HAR_DATA 指向包含原始 MotionSense_A_DeviceMotion.zip 和 UCI-HAR.zip 的目录，后者是内含 UCI HAR Dataset.zip 的官方外层包。依赖仓库路径 studies/kd_joint_20261220 下的 base_ce/model.py、phase1/inputs.py、mechanism_20261222/projection/boundary/matched/folds.csv 和 selection/results/MOT 下的 train.csv.gz、evaluation.csv.gz。均为用户已有输入，未重复打包。若当前仓库调整了结构按历史提交取这几个文件。旧版源中心与旧版训练索引需要配套。versions.txt 依次为 Python、NumPy、pandas、PyTorch CPU、SciPy、scikit-learn。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HAR_REPO=/absolute/path/to/graduate-paper
export HAR_DATA=/absolute/path/to/raw_archives
python code/inputs_edge.py
python code/run_ipf.py --workers 4
python code/entropy.py --workers 4
python code/time_task.py --workers 4
python code/phase_null.py 4
python code/no_g.py --workers 4
python code/scale_input.py 4
python code/replicas.py --workers 4
python code/replicas.py --workers 4 --swap-only
python code/tables.py
python code/verify.py --collect
python code/report.py
```

时间任务、温度、投影参数和种子在各文件中固定。不同平台的 BLAS、卷积与树实现可能改变结果。优先检查先验重建误差、标签顺序、组合约束和成绩口径。组缩放在病态矩阵上会由标准 IPF 转入低维 Newton 对偶求解。只有最终通过行列误差检查的分片进入结果。未保存失败的调试分片。

## 归因边界

相同输入人群被多次查看。所有数字用于筛选假说，不能宣称独立复现、普遍因果、统计确证、SOTA、硬件能耗降低或数学最优训练。报告第 18–19 页列出核对过的出处及原文链接。Gemini 文件中的全部远期预印本并未逐篇核查，本报告不依赖其中未经核实的量化断言。
