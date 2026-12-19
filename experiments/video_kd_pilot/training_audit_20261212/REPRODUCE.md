# 本地复现与材料索引

[论文主要发现](../../../docs/本科112_研究贡献.md) · [训练与验证曲线](training-report.html) · [本轮已计分模型](results/verified_models.csv)

在仓库根目录使用 PowerShell。实验依赖仓库已有的训练代码、原三种子存档、本地 RLVS 与 UCI HAR 归档、学生帧缓存和冻结教师权重。新实验只从 RLVS 的 924 条开发清单和 UCI 官方训练人员中取样。新权重、逐批输出、校验用的额外解码帧留在本目录的 local 下，无需将它们纳入 Git。results 保存清单、已完成训练记录、分数、验证分差和对照统计。训练成本较高，查看报告和做固定预测统计不需要重训。

## 运行环境与目录

本机使用项目 .venv 的 Python、PyTorch 2.7.1+cu126 和 RTX 4060 Laptop GPU。UCI 在 CPU 上跑。原视频头拟合受 OpenBLAS 线程数影响，外层头使用 20 个 BLAS 线程，训练内评估和逐组留一使用 1 个。旧权重对齐要求与存档相同的数值环境。不同 GPU、库版本及批形状均可能影响复现，若重放失败应保留差异记录并单独分析。

~~~powershell
$p = 'experiments/video_kd_pilot'
$a = "$p/training_audit_20261212"
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
~~~

| 目录 | 用途 |
|---|---|
| [results](results) | 原 80 组 A–E、旧三种子重放、代码与输入核对 |
| [results/corrected](results/corrected) | 主实验 F–J、删片对照 K/L、逐片分数与交换、分档、留组提示 |
| [results/uci](results/uci) | 六类 UCI 按人五折、第二次重排与旋转对照 |
| local/fits | 阶段 / 划分和折 / 方法与两种种子。record.json 完成标志、states.pt 权重、outputs.npz 预测和抽样索引 |
| local/uci、local/uci_A、local/uci_B、local/uci_early_*、local/uci_rotated_kd_* | 两套 UCI 训练、验证预测、受试者分数及指定轮次权重 |

## 只复查结果

直接打开 training-report.html 即可查阅第 5、10、15、20、30 轮结果。复算论文的配对表与学习曲线只需现有成绩。下列命令重写派生表，最后两条分别核对清单与验证集分数。不会改动训练权重。

~~~powershell
& $py -B "$a/control_table.py"
& $py -B "$a/directions.py"
& $py -B "$a/build_report.py"
& $py -B "$a/validate.py"
& $py -B "$a/verify_archive.py"
~~~

每个 predictions_阶段.npz 用“划分字母＋折号”作前缀。rows 对应 partitions.csv 的从零起算行号，runs 对应 runs_阶段.csv 的行号，margins 为这些模型在各指定轮次、各评价片上的正类 logit 减负类 logit。epochs 标明保存的轮数。正分差判正类，平局判负类。NLL 由分差直接计算。所有固定预测区间均不包含更换训练语料、换来源的变动。

## 从原始开发数据到新分组

~~~powershell
& $py -B "$a/source_audit.py" student
& $py -B "$a/source_audit.py" encoder
& $py -B "$a/partitions.py" --loo
& $py -B "$a/overlap.py"
& $py -B "$a/verify_sequences.py"
& $py -B "$a/all_frames.py"
& $py -B "$a/verify_sequences.py" --dense
& $py -B "$a/regroup.py"
& $py -B "$a/temporal_inputs.py"
& $py -B "$a/aligned.py" encode
& $py -B "$a/aligned.py" prepare
& $py -B "$a/pro_controls.py" prepare
& $py -B "$a/tier_signal.py"
& $py -B "$a/matched_views.py"
& $py -B "$a/stress.py" prepare
& $py -B "$a/leaveout.py" audit
~~~

全帧筛查在 local 缓存解码缩略图。实际视频或训练设置若已更换，应使用新的实验目录，避免复用既有批次记录。P2 遵循 Pro 的原约束。修正分组中 120 个折、类别、映射单元有 6 个无法用原贪心法达到误差要求，改用一次或两次不相交的供体对换，同时严格检查类、首次跨档数、跨组标记、自配、两视图和两项剂量误差。搜索不使用学生成绩。详见 [pro_controls.py](pro_controls.py)。

## 重训与分析

以下按依赖顺序列示，分步运行即可。中断的模型重新从同一种子开始，完整记录可复用。首次复现原实验需要已有完整旧权重，避免把无法重放的结果当作已核对。

~~~powershell
& $py -B "$a/students.py" replay primary inner tail drop precision mechanism cross hybrid
& $py -B "$a/analyze_runs.py" replay primary inner tail drop precision mechanism cross hybrid
& $py -B "$a/longer.py"
& $py -B "$a/parameter_gradients.py"

& $py -B "$a/corrected_students.py" primary purge random strict inner tail drop mechanism hybrid
& $py -B "$a/analyze_runs.py" primary purge random strict inner tail drop mechanism hybrid --corrected
& $py -B "$a/parameter_gradients.py" --corrected
& $py -B "$a/update_probes.py"
& $py -B "$a/bn_recheck.py"
& $py -B "$a/teacher_pairs.py"
& $py -B "$a/decisions.py"
& $py -B "$a/seed_checks.py"
& $py -B "$a/joint.py" primary

& $py -B "$a/pro_controls.py" train
& $py -B "$a/analyze_runs.py" pro
& $py -B "$a/analyze_runs.py" pro --corrected
& $py -B "$a/batch_checks.py"
& $py -B "$a/leaveout.py" train --only loo_more
& $py -B "$a/leaveout.py" loo_more
& $py -B "$a/control_table.py"
& $py -B "$a/directions.py" --core
& $py -B "$a/directions.py"

& $py -B "$a/build_report.py"
& $py -B "$a/validate.py"
& $py -B "$a/verify_archive.py"
~~~

**已停止的扩展**　M–O、P–R 的划分或教师准备工作只作为过程记录。时间采样的固定换帧学生中途停止，已完成的单个模型留在 local 下。对齐画面及 16 帧学生、三张表全交叉等只有试跑或准备数据，不进入计分清单。上面的 stress.py prepare 用于重建留组提示审计表里原有的 P–R 教师部分，不训练这些学生。

### 早期传感器基线

这部分只用于复查 [UCI HAR 附录](UCI.md)，与 RLVS 论文表格无依赖。

~~~powershell
& $py -B "$a/uci_check.py"
& $py -B "$a/uci_diagnostics.py" --signals
& $py -B "$a/uci_summary.py"
& $py -B "$a/uci_replication.py"
& $py -B "$a/uci_summary.py" --replication
& $py -B "$a/uci_early.py"
& $py -B "$a/uci_response.py"
& $py -B "$a/uci_rotation_cross.py"
~~~

轻量化沿用[同构 8 帧学生的实测](../confidence_tiers/review_dec12/independent/cpu_latency.json)。计时程序见 [benchmark.py](../confidence_tiers/review_dec12/benchmark.py)，测量的是原折 0 的检查点。单线程、FP32、单片前向，不计载入、解码、取帧和缩放。

本机运行期间有过长时间暂停。delay_replay.py 的 video 与 uci 两个命令单独在临时目录从头重训异常耗时条目。video 按原始运行记录超过 90 秒筛查，uci 按原机暂停涉及的目录列举。已验证的条目保留结果，其他机器无需复现耗时异常。训练文件的 seconds 包含等待和暂停时间，不能替代独立测量的前向时延。

## 如何解读各条件

* primary 为同种子 CE、KD 全配对。折内教师只看训练数据，BN 仅按训练片与其镜像逐层重估。原始与重估后的 BN 分数分列。训练指标在未增强的标准输入上计算。
* inner 是训练折内再次整组分出的选轮、校准和阈值对照。外折训练与内层训练片数不同，选择规则有转移误差。阈值变化与正温度校准分别报告。正比例缩放分差不改变默认类别或排序。
* tail 保持顺序、全部样本和步数，重分最后两个批次。尾批达到 16 段的折沿用原结果。drop 为头部 0.2 dropout。precision 仅关闭训练自动混合精度，旧校准和评估仍用 BF16，卷积允许 TF32。strict 在修正 F 关闭 TF32 和自动混合精度，连同校准、评分一并用 FP32。
* mechanism 含硬化教师、同类换分、同档换分、同档其他片均值和教师训练内逐组留一。hard 仍用混合损失和 T=2，温度项的教师目标固定为真类独热。均值不含本片，因此与本片分数有微弱负向关系。loo 会改变教师拟合样本和错误率，无法单独识别教师饱和的因果效应。
* cross 在 A 交叉 4 个初值与 4 个批次/镜像随机流，主实验中已有对角线的 16 对复用。hybrid 是低档精确和高档精确。pro 是 25/75 与匹配幅度对照。新监督实验按学生种子轮换三个供体映射，跨种子变化也包括映射变化。原 P2 仍完整交叉三张映射。
* batch_checks.py 从训练中途的权重、原帧、教师原始分差和换分索引独立恢复第 16 轮首批，复算所有主线监督方式在 120 个配对条件上的损失。
* random 在 F 对训练标签作一次固定打乱，训练分数针对打乱标签，验证针对原标签。
* loo_more 补齐 F–J 后六个种子的留组学生。对每条训练片排除所在素材组，重新拟合教师头。所有折外标签只用于评分。
* UCI 的 kd 固定教师第 80 轮，kd20 只替换为同折第 20 轮教师。rotate 是训练时的小幅随机旋转。rot20、rot80 对学生输入施加相同的旋转，教师看同窗的原始输入。uci_response.py 另对固定验证输入作六个方向的旋转，只测模型响应，不作调参或报告最佳方向。
