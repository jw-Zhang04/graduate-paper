# 阶段 4：复核入口和验收

本目录的 NEURAL_STAGE4_PROTOCOL.md 已在训练前写入。这里只记录运行方式与检查，不给模型优劣结论。阶段 4 全部比较是固定默认强度的**跨教师诊断**，不是对照阶段 3 已调参树方法的性能排名。另有研究理由才可登记新实验，不在当前调用中自动搜索。

## 命令（Windows PowerShell）

```powershell
Set-Location -LiteralPath 'D:\Work\毕业论文\studies\kd_joint_20261220'
$py = 'D:\Work\毕业论文\.venv\Scripts\python.exe'

# 已执行：合成输入的嵌套划分、增强复现、数字及缓存合同；无正式拟合
& $py -B -u -m validation_20261229.neural_stage4_test
# 已执行：真实两库八个外折源池的 80 个配对模板资格，没有训练或评价学生
& $py -B -u -m validation_20261229.neural_source_preflight

# 只有上一阶段让出 GPU 后才执行；单进程，可安全中断后用同命令续跑。
& $py -B -u -m validation_20261229.neural_stage4 fixed
# 仅核对分片的索引、12 项、指纹、有限性。缺一个即不算跑完。
& $py -B -u -m validation_20261229.neural_stage4 verify
```

需要检查第一片而不改默认合同，可在 fixed 或 verify 后加 `--datasets KU --folds 0 --seeds 9101 --steps 1200 --widths 1`。主命令训练三折源池那个教师家族；不需运行 `teachers-inner`。不混用 CPU 与 CUDA 训练缓存，设备是指纹的一部分。

* `neural_oof.py`：给定源池和已冻结的四子折，只用相应拟合人员训练/校温。3/6 轴原生与校温软分支，按学生增强到达顺序分别存入内存。
* `neural_stage4.py`：复用 `perf3_targets.solve_cases`，两个输出周期独立完整退火。验证核对位置行号、全体预测、SHA256 指纹。CE、LS10 本地重新拟合；如阶段 2 锚点在场，要求其输出逐值完全相同。
* 阶段 5 输入：`runs/neural/fixed/{ds}_{h}_{seed}_{steps}_w{width}.npz`，附同名 JSON。每片包含全库评价表位置 `row`、`person`、`y` 和 12 个原始 logits：CE、LS10、Prior3/6、SFixed3/6、KD3/6、DKD3/6、DIST3/6。两库各四折六种子、两个周期与两个容量：共 192 片/2304 个学生拟合，不把控制项算作新增方法。校温 JSON 中的 T 属于源端教师，不是学生后验校温。
* `runs/neural/source_preflight.json`：已用本地数据检查八个源池（三轴/六轴共用），训练侧各类至少有 120 个 KU 窗 / 386 个 MOT 窗；逐对拟合与排除的人都不重叠，两个传感块 log-RMS 方差均非零。只证明本实验可运行，不代表模型效果。
* CPU 合成测试：10 个留一/留二教师对，各仅两步；192 个配对视图，学生加速度重放最大绝对误差约 7.15e−7；完全相同训练重复、仅扰动陀螺对三轴不产生影响、温度训练人排除、缓存无重拟合与校验、原生温度恢复、人员等权、错位评价行拒绝均通过。此项不计入正式教师或学生模型。