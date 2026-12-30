# 复现与审计
在本机毕业论文目录内使用现有虚拟环境。下列命令只重写本结果目录下分析程序自己生成的 CSV／NPZ／SVG，不修改数据集、原项目实现、归档、权重或 GitHub。如需保留首轮产物，请先将本**整份目录**复制为同一父目录下的另一个同级目录，再从副本执行。图和主文不依赖网络。

```powershell
$r='D:\Work\毕业论文'
$d=Join-Path $r 'studies\kd_joint_20261220\local_continuation_20261226\hard_pair_mechanism'
$py=Join-Path $r '.venv\Scripts\python.exe'
$z=Join-Path $HOME 'Downloads\HAR_OAID_可观测增量辅助蒸馏_480模型完整复核.zip'
& $py -B (Join-Path $d 'audit.py')
& $py -B (Join-Path $d 'calibrate.py') $z
& $py -B (Join-Path $d 'pair_rates.py')
& $py -B (Join-Path $d 'verify.py')
& $py -B (Join-Path $d 'figure.py')
```

输入：data/MotionSense_A_DeviceMotion.zip；studies/kd_joint_20261220/selection/results/MOT/{train,evaluation}.csv.gz 窗索引；data/UCI HAR Dataset/train 的 subject_train 控制名单、17 人被选中的 y_train/body_acc 窗；archives/HAR_20261226/matched_cnn/{MOT_body,UCI_body}/test_{seed}_{fold}.npz。源 matched LS 档逐一 SHA 见 source_hash.csv；加密散列在此仅作文件完整性标识。第二阶段完整归档 SHA256 cf83ff978538eb9bb11de1fead99e7c57958d959c7e38dfd9944169563f4a2f8；只以 CPU、受限制 weights_only 模式载入，逐档匹配原 y/person/row、原 logits 与原 argmax。原始模型差距表 replay_check.csv。现有两套 LS 使用相同人员而非独立试验。

- 运行环境：Python 3.11.7、NumPy 1.26.4、SciPy 1.11.4、scikit-learn 1.2.2、pandas 2.3.1、PyTorch 2.7.1+cu126；全程 CPU，单线程。若升级 NumPy 或 PyTorch，先检查受限制归档装载的兼容性，不应关闭 weights_only。
- audit.py：冻结探针和固定重排；probes_people.csv 为真实步态三类低容量探针，people_seed.csv 为真实六类布置；predictions.npz 包含母行索引、真/预测标签，无原始传感波形；parity.csv 保留正反、旋转、尺度误差。
- calibrate.py：固定内层校准，nested_calibration.csv 含各折训练/校准/留出名单、各臂 β、校准损失。nested_people.csv 和 nested_outer_summary.csv 是外折全量；cnn_arrow_people.csv / cnn_arrow_summary.csv 是反演结果。8_phase 行的正确率、翻转率只是同一未平移原波形值，**仅余弦**做了 8 相位计算。
- pair_rates.py：仅补充解释已冻结预测的平路/楼梯及上下楼条件错误，不改变任何特征、拟合超参数、准入门槛、外折或种子。pair_rates_people.csv 有原始逐人记录；pair_rates_summary.csv 以百分点报告 Δ，误判率负数是改善。
- verify.py：用 sklearn 从逐窗硬预测独立复算 1,476 行原部署人员×种子×方法的六类及困难三类 F1，最大误差 4.27×10⁻¹⁴。另以配对人员和种子分别独立重抽 20,000 次，敏感性见 joint_person_seed.csv。主文默认区间固定已有折/训练，人员重抽 10,000 次。不要用窗口重抽来代替有效人员样本数。
- figure.py：仅使用 CSV 和 Python 标准库重建 evidence.svg，无拟合步骤。
- 固定主合同 SHA256 75fb604adc11e003710b408b3a3b881957e47961e70223671aa5345661d1b42f；二级补充合同 4f4bd2b55a789f16c124513795c03d7c209b61d6ebd26fdf18f76dd0ad6da46f。
- MotionSense 6 类原顺序为下楼、上楼、平路、跑、站、坐；UCI 顺序为平路、上楼、下楼、坐、站、躺。楼梯→平路取两种真实楼梯类误判率等权，而不是按窗数混池。在共同 6 类预测上，hard 是完整六类混淆矩阵前三个 F1 的平均；hard_only_macro 是只取真步态、仅在步态内预测，二者不可混报。matched_cnn 与 OAID 基线值不同，应在同一批原 LS 种子/文件上做配对，而非借用另一表的均值。
