# 动作分析的口径与复算

本次是读过分库结果后的探索。各表优先报告每类召回率，即真实为该动作时被判对的比例。比较先在每个人、每个种子内计数，再平均种子和人员，跨库时三个库等权。不会用窗口更多的 WISDM 代替三库总体。每个错误方向的分母是该人的该类全部窗口。没有进行跨库合并训练。

## 三种数据范围

1. 原始与对齐。读取 [selection](../selection/reproduce.md) 既有逐窗预测，保留原来的模型、用户与测试窗。原始标签为 KU-HAR 六类、MotionSense 六类、WISDM 手机五类。把上楼、下楼同时在真值和预测中映成楼梯，把跑步和慢跑作为近似家族。合并后，上下方向互相认错也会被视为楼梯判对，较原任务更宽松。原始标签的各人宏 F1 必须逐一还原归档。主读数使用 CE 硬标签学生。E2、PG2、U2、G2 为温度 2、软监督权重 50% 的四种监督，baseline 与 teacher 是各折内选出的不同方案。
2. 全动作。按库、设备独立训练，沿用三轴学生卷积结构，输出类别数跟随本库。MotionSense 用全部 15 试次，另两库使用全部 18 类。WISDM 先算手机，再针对细小手部动作事后补算腕表。保留原有人员折号，新增编号按种子 20261222 打乱，按人数依次填入最小的折。手表、手机人员折号一致，比较仅配对两端都有的人员动作，未假设传感器时钟同步。两侧拟合池略有差异，无法隔离位置、硬件和采样质量的单独效应。未加入陀螺仪或教师。行动标签数、受试者范围、评价试次和训练预算有变，不能把两套表的差值直接解释为加类的效应。
3. 真实切换。单独读取仓库早期 OPPORTUNITY 研究的三轮 event_scores.csv。背部惯性信号、三人逐一留出、末端标签模型，和当前手机三库实验不同。标注前动作至少 78 个采样点，后动作至少 0.5 秒，无边界时间缺口且输入完整。1,203 次非空相邻变化中，376 次前态过短、18 次输入缺失、4 次后态过短，余 805 次。每约 0.1 秒一次输出，连报三次新类才确认。观察至下个标注变化或 5 秒中较早者。事件等权，三组种子平均，未把三次预测算成三件事。提前报出指边界前一秒有过连续三次新类输出，不一定是物理错误。检查短时动作时，另对持续至少 1 秒的动作统一考察首秒。早期原记录仅存本地。

## 全动作训练

- 复用 [项目环境](../selection/reproduce.md) 和[学生模型](../base_ce/model.py)。4 折 × 6 种子（9101–9103、9201–9203）× 4 套输入，共 96 次训练。按人隔离，2 秒非重叠窗，每窗 100 个三轴读数，RMS 归一化和原旋转、时间增强。按类等权，类内按实际有该动作的人员等权。AdamW 初始学习率 0.003，余弦至 0.0003，批量 96，固定取 600 步与六次遍历所需步数较大者。记录中点和终点，统一报告终点，不按外层成绩挑选。保留逐窗判决和训练程序，未另存全动作权重。
- [MotionSense](https://github.com/mmalekzadeh/motion-sense) 沿用重力加线性加速度及原网格。[KU-HAR v5](https://data.mendeley.com/datasets/45f952y38r/5) 使用去重力的原始流。含批量时间戳的额外录制先按同一时刻平均，全部按时间插值，回跳大于 1 秒的整段剔除。[WISDM](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) 按原包 activity_key.txt 映射 18 类，跳过字母 N。分设备、人员、动作去重后独立切窗。KU-HAR 与 WISDM 每窗至少 32 个不同时间点，最大缺口 150 ms，插值不跨窗。
- KU-HAR、WISDM 同一完整三轴窗口出现多次时，同一人同动作留一份，跨人或跨类别两侧都剔除。KU-HAR 的 1002_L_5、1053_F_1 两段时间回跳。余下 30,071 窗里，同一编号跑步有 45 对重复，乒乓球跨编号有 64 对完全相同。共少 173 窗，1089 没有剩余有效窗。最终 88 个编号，乒乓球只剩 9 人。跨人重复文件未进入之前的六类评估。检查覆盖完全相同的窗口，未判定原始文件的身份归属。[明细](results/KU_duplicates.csv)
- MotionSense 复用原有 13,952 窗的全试次池。1 号坐姿试次 5、13 的三轴信号有 102 对重复窗，均在同一折。为重放已保存的模型判决，脚本核对后保留两次，不能把这两段视为独立录制。[训练复核和限制](../training_check/README.md)

## 复算与数据字典

在仓库根目录运行，第一条会重新训练并更新本目录输出。已有全动作预测时可跳过第一条。切换分析另依赖本地 studies/har_policy_20261127/research/round6_policy 下的事件明细。

```powershell
$dir = "studies/kd_joint_20261220/action_review"
$py = ".\.venv\Scripts\python.exe"
& $py -B "$dir/all_actions.py"
& $py -B "$dir/compare.py"
& $py -B "$dir/transitions.py"
& $py -B "$dir/report.py"
```

- [各类结果](results/recognition.csv)与[错误方向](results/mistakes.csv)中的 original、common、full 分别为原标签、对齐标签、独立全动作训练。F1_present 只在有此真实动作的人中算该类 F1；全动作中部分人有缺类，主表用召回率。leading_people 允许并列，排除未出错的人。seed_min、seed_max 是六次分别按人平均后的范围。
- [跨库均值](results/common.csv) · [跨库误判](results/common_mistakes.csv) · [人员干预差](results/common_changes.csv) · [逐人结果](results/people.csv.gz) · [手机腕表](results/sensors.csv)
- [标注事件](results/transitions_all.csv) · [按人](results/transitions_person.csv) · [按时长](results/transitions_duration.csv) · [统一首秒](results/transitions_one_second.csv)
