# 如何复核第九阶段

[主结果](README.md) · [原方案](protocol.md) · [追加诊断](horizon.md) · [真实 AdamW 步](step/README.md)

## 数据、模型与划分

[UTD-MHAD 发布页](https://personal.utdallas.edu/~kehtar/UTD-MHAD.html)提供 [惯性压缩包](https://personal.utdallas.edu/~kehtar/UTD-MAD/Inertial.zip)和[示例代码](https://personal.utdallas.edu/~kehtar/UTD-MAD/Sample_Code.zip)。本机原件位于仓库的 data/UTD_MHAD_cache。示例 show_inertial.m 与实际数组用于核对六列含义。不同动作使用不同佩戴位置，模型可能借佩戴部位区分一些动作。27 类全部纳入，未用骨架、视频或试次编号。

- 试次 1、2 共 432 段。试次 3、4 共 429 段，缺失人员 1 动作 8、人员 6 动作 23、人员 8 动作 27 的第四次。固定居中 100 点，每段一次。动作在程序中从 0 计数，前述编号从 1 计数。每人仍有全部类别。独立试次不等于跨日复录。
- 外折按人分成 4 折。每个学生外层用 6 人 324 段拟合，仅在外折的两人新试次计分类主成绩。内层再留两人，训练 4 人 216 段，验证另两人的 108 段。每个交叉打分教师再排除被打分人员所在折，外层教师用 4 人，内层教师仅有 2 人。单独为余弦指标提供参考的六轴教师用 6 人训练。第九阶段的 MotionSense 结构对照沿用[原有划分](../phase1/inputs.py)。
- 加速度逐样本按三轴合并均方根归一化。沿用[第一阶段](../phase1/train.py)的 64 维统计量、128 树 ExtraTrees、最小叶样本 5、教师种子 7201。学生 AdamW，学习率 0.003，权重衰减 0.01，批大小不超过 96。蒸馏温度 2、软硬等权，温度平方补偿。六个学生种子为 9101–9103 和 9201–9203。
- 原 CNN 在 27 类下有 3,087 个可训练参数。GRU 每四个相邻时刻打包为一个 12 维输入，共 25 步、隐藏宽度 20，池化后输入 40 维分类头，共 3,147 个参数。两模型参数量接近，未匹配实际延迟、算力或最优训练轮数。
- 每个排除组合与种子，原始 P 和 R 中改动量较小者向 H 混合，得 Pm、Rm。观察到的所有主实验均为 Pm=P，Rm 为 R 向 H 混合。相同目标且选轮相同的臂直接复用预测。输入时只变软标签。两种架构共享教师、分组和同一批次序列，参数维数不同，初始化只在各自架构内配对。
- 每个外折、每个目标用六种子、所有内层验证人的平均 NLL 选轮。两折同时排除时共用一次拟合，分开核算两个验证方向。按每人完整类别宏 F1、再按种子与人平均。准确率、NLL 和同人同动作内中心化的条件余弦独立计算。净正确数是重复试次的累计变化，不当作独立样本。
- 方向由该拟合池中本人的平均 E 减同打分折同动作共享目标得到。每种方案相对 H 的独立录制平均 logits 差与该方向做内积。取动作等权、可用外折等权、种子及人员等权。未见人角色保持方向和试次不变，换成未见过该人的学生。方向只用于离线评估。响应差随模型分数尺度变化，跨架构比较方向与人次，不用绝对大小判断强弱。
- 所有新增训练和复算均由 Codex 在本机运行。未作学生本人独立复现或第三方盲验的声明。

## 只用保存的预测复算

在仓库根目录用 PowerShell 运行。脚本只依赖本项目虚拟环境和结果文件。旧 CNN 使用已有 MotionSense 第一、四、七阶段及 [b25eccd 复核](../review_b25eccd/README.md)的逐人预测。此处只比较其固定 30 轮结果。旧 Hu 只有未见人员终点，未用于熟悉人员响应测量。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$n = 'studies/kd_joint_20261220/phase9'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B "$n/evaluate9.py"
& $py -B "$n/evaluate9.py" UTD/CNN_long UTD/GRU_long
& $py -B "$n/verify9.py"
& $py -B "$n/figure.py"
~~~

[评分](evaluate9.py)生成 levels、summary、scores 与 profiles。区间按每库人员和六个种子分别有放回抽取，配对保持，重复 20,000 次。共享训练折、多次使用同一试次和仅一种教师都限制外推。图使用 Microsoft YaHei。

[独立核对](verify9.py)用 scikit-learn 重建逐人 F1、对数概率直接计算 NLL，另从原始组概率总和构造测量方向，直接计算匹配组分数差。geometry.csv 保存事后分解的方向和尺度项，验证两项相加等于原始内积。复查选轮、训练记录与 KL 匹配。内层诊断在 [training.csv](results/training.csv)，runs 为验证方向与种子组合数。相同排除组合的两行对应同一个拟合模型。

## 从信号重训

需要上述原始惯性压缩包、data/MotionSense_A_DeviceMotion.zip 与原有阶段数据。沿用上面的环境变量，以下命令会重写本阶段相应训练输出。先跑主实验，再跑诊断，最后运行复算命令。

~~~powershell
& $py -B "$n/replicate.py" UTD MOT
& $py -B "$n/replicate.py" UTD-long
~~~

[训练程序](replicate.py)的 UTD-long 分支只写入独立子目录。重建教师目标后与原始数组逐值比较。延长预算的内层全过程前 30 轮必须重现主实验记录。数据集目录中的 index.csv、teachers.csv、targets.npz 对应试次、教师排除记录和软标签。模型目录中的 inner、curves、selection、fit、matches 和 predictions 对应内层记录、汇总曲线、选轮、训练记录、匹配强度与输出。step 子目录另有独立复跑命令。
