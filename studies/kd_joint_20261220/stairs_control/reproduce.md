# 复算路径与口径

此目录使用 Windows 本地项目。脚本在 [原人员折](../selection/cohorts.py) 和 [轻量学生](../base_ce/model.py) 上工作，不能只复制本目录到空机器。结果是助手运行的先导研究，尚非学生本人独立复现。

## 数据与分割

- [WISDM 507 手机 A–E](../../../data/README.md) 用 [原双流切窗](../motion_kd/capacity/wisdm.py) 和 [独立加速度切窗](../review_1785bd2/acc_only/wisdm_accel.py)。无需解压 data/WISDM_507.zip。训练全池 21,357 窗，四外折轮流评分 21,407 窗，参考教师只在 [双流可对齐](../selection/wisdm_reference.py) 的 21,268 个评分窗有定义。每个人只在相应外折参加一次测试。提到“训练人”时指当前学生的 36 人训练集，不能把 21,357 当成单次训练窗数。
- 复用原树目标、原三轴 CE 的 600 步检查点和 [三库选择](../selection/results/WISDM) 分数。重放前序分支依赖 [正向与中点存档](../wisdm_direction/results)。窗索引、折号、原 CE 分数和高权重树 G、O 模型不吻合会中止。两个研究目录都要保留。
- 外部录制是本地已有的 [Shoaib 五部手机数据副本](https://github.com/Koyel1234/Human-Activity-Recognition/tree/dd3dac5af61c1109c23efdebf82ec2b210ad05ec/Raw%20Datasets/DataSet)，文件 data/imu_intake/Shoaib_Koyel_dd3dac5.zip。使用包内原始 Participant_1.csv 至 Participant_10.csv 及 Readme.txt。此前其他研究核过该资料的导出单位，未使用其本轮预测形成 WISDM 假设。数据说明记录十名 25–30 岁男性，五台设备同步记录，仅用两侧裤袋含重力的 Ax、Ay、Az。每动作 9,000 点，以给定 50 Hz 的行序切窗，时间戳以低精度科学计数法写出，不能复原采样抖动。上楼和下楼合并成楼梯。第 8 人的原标签 upsatirs 是该位置唯一的上楼段，读取时统一为 upstairs。每人每侧 540 窗，其中楼梯 180 窗。相同录制的两个口袋不能计成两人。未对输入做方向选择、二次拟合或外部校准。
- [独立重算](margin_audit.py) 另从列名读取、归一化和推理。[两秒窗核对](results/decisions/overlap.csv) 用原加速度浮点值逐项比较，10,800 个外部窗无完全重复，与训练池也无完全重合。这项检查不能凭信号证明现实身份互异。另一归一化路径的 [外部楼梯复算](results/decisions/replay.csv) 覆盖 3,600 窗 × 4 折 × 6 种子 × 2 种教师 × 5 个分支，分类差异为 0。

## 运行

本轮用项目 .venv，Python 3.11.7、PyTorch 2.7.1+cu126、NumPy 1.26.4、pandas 2.3.1。六轴教师在 RTX 4060 Laptop 上训练，学生用 CPU，工作进程内限制为单线程。只复算本轮数据表无需训练。下列 PowerShell 命令从项目根目录运行。

~~~powershell
Set-Location -LiteralPath '.\studies\kd_joint_20261220\stairs_control'
$py = '..\..\..\.venv\Scripts\python.exe'
& $py -B teacher_quality.py
& $py -B stair_effects.py
& $py -B pairing.py score
& $py -B pairing.py fixed score
& $py -B application.py
& $py -B figure.py
~~~

如果从原数据和前序研究存档重建本轮，请在独立副本中使用空的本轮 results 目录。不要在原存档里混用新旧运行。深度教师、分叉、配对及选步会复用已存在的完整文件，自动续跑不代表重新拟合。完整次序如下，每步成功后再进行下一步。

~~~powershell
& $py -B deep_fit.py
& $py -B student.py
& $py -B teacher_quality.py
& $py -B target_groups.py
& $py -B run_stairs.py
& $py -B stair_effects.py
& $py -B pairing.py
& $py -B outside.py
& $py -B margin_audit.py
& $py -B pairing.py fixed
& $py -B outside_pair.py O F
& $py -B inner_teacher.py
& $py -B select_steps.py
& $py -B verify_training.py
& $py -B application.py
& $py -B figure.py
~~~

其中 outside.py 与 outside_pair.py 只做冻结推理。涉及外部录制的四个文件夹分别为 results/pockets、results/decisions、results/correspondence 与 results/fixed_correspondence。跨计算环境训练未保证逐位相同。

## 关键实现

### 教师角色

[深度教师](deep_fit.py)有 155,237 个参数。输入加速度除以 10、角速度除以 3，保留原三轴，另加模长、沿平均加速度方向的投影、垂直于该方向的模长和一阶差分模长。两个传感器一起作随机旋转与时间变换。四个残差块的通道数为 32、48、80、80，均值及最大池化后采用 0.25 Dropout。重力方向在短窗中是近似值。训练计划见[首轮约定](protocol.md)。

- 实际训练目标用 6 种排除两折的组合，参考教师用 4 种排除一折的组合，[选步](inner_teacher.py)时另用 4 种排除三折的组合。每个组合 3 个独立初始化，共 42 次拟合。对每个窗口先平均 T=1 的概率，再采用原实现的平方根归一化得到 T=2 的目标。[人员清单](results/teacher_ledger.csv)记录实际打分人所在折以及哪些人参加了教师拟合。
- [教师评分](teacher_quality.py)单独重建实际提示、单成员、旧树教师与 CE 在相同时间点的分类。实际提示每人参与三次不同外层排除条件，先在该人内平均。同拟合人员基准为 [18 次内层 CE 重放](student.py)，配对验证表共 432 行，另一个基准直接重算原 36 人 CE 的同窗预测。三折参考教师的 KL 不进入学生训练。单成员准确度与三成员平均概率的准确度不同。

### 中点分叉与人员配对

1. [目标构造](target_groups.py)保留组内列均值与每窗真类概率。P 是从 G 指向 U 的缩放方向，沿用旧反向合法性规则，故 O 使用 P 的变化，不能代替足量 U。两种教师的 48 个非楼梯分组均可以直接缩小 O 的原方向得到 R，无需缩小 F。核对表见[树](results/targets/tree.csv)和[深度](results/targets/deep.csv)。同一评分折与动作内的均方根距离在 R 与 F 间相等，不要求不同教师的目标变化相等。
2. [分叉训练](run_stairs.py)按[原学生输入重放](../motion_kd/capacity/train_width.py)固定四折、六种子。两教师、两权重、四折、六种子共 96 个训练中点，每个从同一状态复制五个分支，包括模型、BN、AdamW 和学习率。第 301 步核对分类头梯度相同。原树高权重的 24 个中点及 48 个对应终点均与旧模型逐项相同。示例名 fold0_9101 表示第 0 折、种子 9101。每个 runs 子目录保存检查点、原训练窗与外测 logits、首次特征层梯度差、逐人结果、改判和配对区间。
3. [换人干预](pairing.py)及[推导](pairing_protocol.md)将每次训练的三组置换先在人和种子内平均。对照按外折、打分折、人员和动作构造，两种教师复用同一映射。每组记录真实与置换目标的加权一阶、二阶约束误差和改动方向。真实分支若未缩小就直接复用原模型。原 O 与[追加 F](joint_protocol.md)分别核对，不能把两项间的差异定量解释为楼梯概率的独立贡献。
4. [逐人评价](stair_effects.py)先按人与种子得到差值，按人等权，人员和配对种子各重抽 25,000 次，随机源为 22122026。外部数据先平均两侧与四个拟合折。区间条件于固定模型、训练划分与教师，不含重新训练和选型的变异，各子对照没有做多重性校正。两种教师、种子、置换或左右口袋都不能增加独立受试人数。
5. [判决分解](margin_audit.py)在真实楼梯窗上用楼梯分数相对其余四类均值的差 S，减去最强非楼梯动作相对同一均值的差 B，得到精确分类间隔 S−B。将两模型的 S 与 B 按两种替换顺序切换，平均两次指示函数的增量，逐窗相加严格还原召回变化。分解对所有类别同时加常数不敏感，但它是基于已训练模型的判决核算，不是中介因果效应。

### 选步和端点损失

- [公平选步约定](selection_protocol.md)和[程序](select_steps.py)在 6 个无序折对、3 个内层种子上各训练 CE 及 4 种目标 × 2 个权重，共 162 条轨迹。锁定[逐折读点](results/selection/selected.csv)后再做 4 折 × 6 种子 × 9 条件共 216 条外层轨迹。重用 600 步评估固定预算。每个条件分别选步，不从 9 项里挑外测赢家。硬标签内层和外层 600 步均与原存档吻合。
- 运行期间在第零步复制优化器曾触发学习率调度器的包装警告。独立用新优化器和另一种损失写法重放第 0 折种子 9101 的 E25 与 PG50，逐步核对余弦学习率并比对[三次读数](results/selection/fresh_optimizer.csv)，参数、BN 和输出均一致。交付代码从零重新建立每条轨迹的优化器。再次完整重放该折该种子的 9 条训练轨迹，14 个检查点、24 个保存数组均相同。中点续训仍复制已有优化器状态。
- [应用与损失复算](application.py)按[已有端点公式](../selection/group_reward.py)加入软权重系数，目标差分成每人每动作的均值和窗内偏差。冻结模型上平均项奖励为人动作等权的 αT 乘均值方向与两模型分数差的内积。扣去此项只是在相同输出上重新计算损失，不会模拟重新拟合。投影使用[原代码](../review_1785bd2/replay.py)。
