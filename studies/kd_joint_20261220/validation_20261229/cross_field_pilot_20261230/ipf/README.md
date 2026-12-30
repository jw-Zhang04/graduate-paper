# 云端四个软标签目标：本地源端配对先导

先看 `results_24101_24102/RESULTS_CN.md`（须待两种子全部计算完成），再读 [预冻结方案](PROTOCOL.md)。标签并未并入论文主方法。新建文件全在本目录，源研究、数据和已封存评估结果未修改。各库先按冻结人员名单排除外层 h=0，保持原生动作、数据流和受试者次序，跨三个源折作轮换验证，不做跨库拼接。

在原项目实测 Windows/Python venv/RTX 4060 Laptop GPU。PowerShell 在毕业论文根目录运行：

```powershell
$py = '.\.venv\Scripts\python.exe'
$d = '.\studies\kd_joint_20261220\validation_20261229\cross_field_pilot_20261230\ipf'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& $py -B "$d\preflight.py"
& $py -B "$d\pilot_run.py" cpu-real
& $py -B -u "$d\pilot_run.py" fit --execute-gpu --datasets AICOS KU WISDM
& $py -B -u "$d\mot_native.py" check
& $py -B -u "$d\mot_native.py" fit --execute-gpu
& $py -B "$d\score_pilot.py"
& $py -B "$d\REPORT_TEMPLATE.py"
```

原始输入使用项目已有的四库原始传感信号、注册的原始窗口表和 Stage 3 的源端拟合代码。各类权重不是原始窗口频数，而是每一训练批次的原生损失权重，按批归一后合并。CPU 实数值预检只读归档代码 transfer.py/factors.py/entropy_math.py（文件摘要在 `cpu_real.json`）；主训练不依赖云端预测或标签。冻结脚本/配置摘要见 `frozen_implementation.json`。历史训练代码摘要及独立加载器的源人员数/窗口数在 `preflight.json`；本次版本每格均重跑 Prior6，不逐位一致时全部基线当场重训。

- `shards/*.npz`：未校准 logits、内层 held person/y、零起算的源端 evaluation 表行号（先剔除 h=0，保序，非全库行号）等。每格 JSON 记录文件摘要、训练与验证人员、基线重新拟合/复用、配对验证顺序、所用步数、熵控制可行性和 IPF 数值审计。
- `designs/*.npz`：每条训练流的 pi 和按行归一的非真类分配矩阵（非完整软标签），可独立重算 IPF、总变差、流入量、条件熵。
- `results_24101_24102/`：levels、deltas、decomposition、flows_summary、stability 为聚合结果；scores_person_seed、class_person_seed、flows_person_seed 保留按库/内折/人/种子的原表。表中的 equal_libraries 表示四库等权。修复与误伤、walk_to_stairs 等方向指标均为占各人所有验证窗口的百分点，条件 F1 则另列逐动作结果。
- 所有新目标在同一 6.8K 学生上使用三轴加速度输入，六轴信息只在训练期构造标签。所有完整基线仅比较冻结强度及步数，非各自重新调优的最优模型；不能冒称能替代主研究独立调参、或在外部新库上优越。

## 揭盲前修正：MotionSense 原生数组顺序

原 Stage 3 六轴 trial 数组传入逐窗 RMS 时 stride=(2400,4,400)。初版适配器先复制为 C 连续，导致 17.955% 训练张量浮点元素末位变化 (max 9.54e−7)，1200 次优化后引起显著 logit 差。源端人员、标签、原始传感值不变；在查看任何最终成绩之前，已决定保留原布局、重建独立原生三轴验证输入并在单独子目录重新做全部 MotionSense 的配对。计分器硬性读取 `corrections/MOT_native_layout/{shards,designs}`，校验其专属实现摘要，不读取初版 MOT 产物。其他三库仍以各自已冻结实现及配对基线为准。初版 MOT 会在试验结束后标为排除、单独留存。
修正前未查看任何结果指标；在修正版分片产生之前，计分器另行锁定：若原生布局 MOT 任一格重放 Prior6 的原始 logit 最大偏差仍超过 2e−5，则停止计分并调查。该阈值用于路径回归测试，不是对真值计算的性能门槛。

熵匹配搜索上界从 1 起每次乘 1.5（不是乘 2），直到匹配或一次越过 8，因此最终上界是 11.390625。“未匹配”只指这个冻结范围。
