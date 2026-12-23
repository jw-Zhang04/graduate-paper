# 数据范围与复算顺序

[研究框架](../CONTRIBUTIONS.md) · [机制审查](README.md) · [原始数据与许可](../../../data/README.md) · [分折与窗口](../selection/reproduce.md) · [AICOS-HAR](../independent_20261222/reproduce.md)

## 直接查数

| 问题 | 文件 | 筛选和计算 |
|---|---|---|
| 两步投影是否必要 | [报告与命令](projection/joint/README.md) · [主比较](projection/joint/effects.csv) · [保序代价](projection/joint/ordinal/geometry.csv) · [保序补充](projection/joint/ordinal/effects.csv) | 先读 P2−J，再用 O−J 和 P2−O 区分次序与间距。KL 在混合前计算，真类概率差在混合后计算 |
| 混合后的间距与保护 | [证明](projection/postmix/theory.md) · [复算方法](projection/postmix/README.md) · [144 格汇总](projection/postmix/geometry.csv) | 仅统计训练目标。M 保持最低真类概率，V 列还保留 P2 总量方差，cap 列再限制单窗损失 |
| 同人同动作内换窗 | [训练与复算](projection/pairing/README.md) · [配对差](projection/pairing/effects.csv) · [动作误报](projection/pairing/edges.csv) | P2−Swap6 和 Acc−Swap3 为两种教师的配对收益。D6−D3 为二者的差。Swap6 和 Swap3 各取三套计分的均值 |
| 训练来源与动作对筛选 | [训练与复算](projection/relations/README.md) · [来源分摊](projection/relations/sources/effects.csv) · [筛选清单](projection/relations/decisions.csv) | KU-HAR 切换三轴与六轴，MotionSense 切换错配与原配。四库 Rel 只用训练人选动作对，Dose 和 Rotate 分别控制强度和候选名称 |
| 逐窗保护重训 | [结果与命令](projection/postmix/retrain/README.md) · [动作表](projection/postmix/retrain/actions.csv) · [楼梯分摊](projection/postmix/retrain/stairs.csv) | 144 格各训 Cap、MV、M、P2、LS10。native 为原生类别，five 仅合并真值和预测标签 |
| 真类固定时的错类知识 | [报告与命令](projection/joint/use/README.md) · [差值](projection/joint/use/effects.csv) · [同人更换教师](projection/joint/use/matched.csv) | Rival−LS10 与 P2−C 检验相对均分的收益，Rival−RotR 与 P2−RotP 检验同等强度下名称的作用 |
| 跨人员实际更新 | [报告与命令](projection/cross_update/README.md) · [一步复核](projection/cross_update/audit.csv) · [按折与种子配对](projection/cross_update/paired.csv) · [最终差值](projection/cross_update/effects.csv) | 一步看 Cross 的 audit_hard。正式外测看 metric 为 F1 的 Cross−LS10 和 Cross−Dose，主效果按人后按库等权 |
| 逐窗选择能否超过标签平滑 | [报告与复算命令](projection/selective/README.md) · [配对差](projection/selective/effects.csv) · [逐人数据](projection/selective/people.csv.gz) | 主比较用 F1 的 Select−LS10。以 LS10 为参照，prior_net 和 other_net 之和等于准确率差，均按全部窗口计 |
| 人员均值投影 P 与两步投影 P2 | [推导与结果](projection/README.md) · [绝对成绩](projection/levels.csv) · [配对差](projection/effects.csv) | metric 为 F1 时查 P2−P、P2−LS10。P2−Fold 只改变投影分组，harmed 为相对 CE 改错率的差，负值表示减少 |
| 保留纠错与破坏已有判断 | [估计与区间](correction/estimates.csv) · [逐人](correction/people.csv.gz) · [窗次](correction/counts.csv) | tree4 含 AICOS、不含 HARBox。deep2 为 MotionSense、WISDM 同一批人。base 为 P 或 CE，retained 为保留率，harm_left 包含新错，vs_ 前缀为宏 F1 差 |
| 三库换教师 | [宏 F1 分摊与共同窗口](correction/teachers.csv) | 按库深度减树，三库等权。fix、harm、swap 均带符号，其余是原始窗次 |
| 双教师交叉 | [监督交叉与投影](teacher_mix/README.md) · [逐人](teacher_mix/ep_people.csv.gz) | TT、DT、TD、DD 先列真类来源，再列非真类比例来源。首选对手的复算示例见实验第 2 节 |
| 人员差异与真实对应 | [分差](results/contrasts.csv) · [换组](regroup/results/change.csv) | 取 F1 的 E-P、V-R。每个重排先单独计分，再在同一人同一种子内平均 |
| 哪部分参数足以响应 | [训练](path/results/training_summary.csv) · [外测](path/results/test_summary.csv) | 01 仅分类头变化，10 仅编码器变化，11 完整训练 |
| 强教师资格与学生选步 | [教师](motion_teacher/teacher_summary.csv) · [选步](motion_teacher/choice/selected.csv) · [分差](motion_teacher/choice/contrasts.csv) | own 各自选择，common 用 CE 选择。50-25 在同人同种子内作差 |
| 原强度换配 | [判决与复算](full_strength/README.md) · [分差](full_strength/effects.csv) | E−F 是原强度实配减合法换配，V−S 沿用相同的供受关系并缩小偏移，interaction 是前者减后者 |
| 反向约束 | [支持范围与实训](strength/README.md) · [逐格结果](strength/cells.csv) | main 是改配人数与距离均达标的子集，其他列见实验记录 |
| 延长训练与简单基准 | [训练长度](motion_teacher/budget/README.md) · [附加对照](motion_teacher/budget/comparators/README.md) · [走路误报](motion_teacher/budget/walk.md) | 追加 900 和 1,200 步。解耦蒸馏采用匹配平均非真类质量的系数 |
| 四格与净纠错 | [逐人表](factorial/results/scores.csv.gz) · [事件](factorial/results/events.csv) · [训练与判决](factorial/results/links.csv) | panel 中 MOT、WISDM、KU 为树，strong 为 MotionSense 深度，deep 为 WISDM 深度。original 为原预算，25、50 为共同预算 |
| HARBox 主检验 | [复算入口](../harbox_20261222/reproduce.md) · [逐人读数](../harbox_20261222/results/scores.csv.gz) · [跨来源配对](../harbox_20261222/results/combined.csv) | 深度主检验与树教师复核共用 92 人，原强度的 E−P 与缩放后的 V−R 分读 |
| AICOS-HAR | [逐人结果](../independent_20261222/results/people.csv) · [设备分组](generalization/README.md) | 仅在其预先约定范围内解释，设备标识不等于实体手机 |

四格逐窗预测存放于 factorial/results/库代号/预算/fold外折_种子.npz，键 CE、I、G、U、P、E。行顺序为对应[三库索引](../selection/results/)下 evaluation.csv.gz 过滤该外折后的原序。共同预算 50 的第 1 折复用 original。以下命令在本页目录运行，只读已提交数据。

~~~python
import pandas as pd
s = pd.read_csv("factorial/results/scores.csv.gz")
x = s.query("panel == 'strong' and regime == '50'").pivot(
    index=["h", "person", "seed"], columns="arm", values="F1")
assert len(x) == 144
print((x.E-x.P).mean())  # 0.02465845 个百分点
v = pd.read_csv("factorial/results/events.csv")
print(v.query("panel == 'strong' and regime == '50' and pair == 'E-P'")[
    ["fixed", "harmed", "net"]].sum())  # 788, 785, 3
~~~

## 重训依赖

保留结果表和关键留出预测。保留两库深度教师的参数、训练记录和评分，以及跨试次分析参照。原始传感器包、训练增强流、重复学生权重和训练完成标记留在本地。其他页面描述的这些路径为完整运行后的布局。直接查表不需要 GPU。完整重训需原始包、既有研究依赖与 CUDA，建议在单独副本操作，部分脚本会写回结果。

本轮环境为 Python 3.11、PyTorch 2.7.1+cu126、RTX 4060。以下是脚本依赖顺序，路径相对本目录。先按[原主表](../selection/reproduce.md)、[WISDM 教师](../stairs_control/reproduce.md)、[同步视图](../reviewer_20261222/views/README.md)生成输入与原始端点。旧版重排另见[原窗方案](../reviewer_20261222/assignment/README.md)。

1. 主比较依次运行 `fit_allocation.py`、`measure.py`、`response.py`、`common_state.py`、`summarize.py`、`outcomes.py`。动作分摊需要先有[四库动作表](../independent_20261222/actions.md)。
2. 换组用 `regroup/refit.py` 依次传 prepare、train、measure，再运行 `regroup/compare.py` 和 `outcomes.py regroup`。网络路径用 `path/pin.py` 和 `path/readout.py`。跨试次参照及诊断见[对应说明](transfer/README.md)。
3. MotionSense 深度教师在 motion_teacher 下依次用 residual.py、quality.py、students.py、students.py measure。路径实验用 students.py path。compare.py、compare.py path、cross.py、swap.py 依赖已生成的相应参照和模型。
4. 在 motion_teacher/choice 下依次运行 inner.py、train.py inner、choose.py、train.py outer、analyze.py。核对已锁定的选择，不按外测重选。
5. 四格补训用 `factorial/complete.py`，汇总用 `factorial/account.py`。前者重放旧端点并检查一致性，后者需要完整的本地运行文件。上面的只读示例可独立使用。
6. [交叉实验](teacher_mix/README.md)另用两套原始评分构造混合目标。[纠错检验](correction/README.md)直接用原始 P、E，不依赖混合目标。

## 复算保留纠错实验

从仓库根目录用项目 Python 运行，评分只需 NumPy、pandas 和已保存分数，会改写该实验的四张结果表。

~~~powershell
$d = 'studies/kd_joint_20261220/mechanism_20261222/correction'
& .\.venv\Scripts\python.exe -B "$d/analyze.py"
~~~

- [评分](correction/analyze.py)读取 [训练核对表](correction/training.csv)和同目录六份 NPZ。键为 fold外折_种子_方法，行序与各库 evaluation 过滤外折后的原序一致。三库原始 P、E、CE 来自上面的 original，AICOS 三个参照随新分数保存。更换教师的旧判决来自 [full_strength](full_strength/README.md)。脚本逐人核对原 F1、纠错恒等式和宏 F1 分摊。
- 只在重训时先运行同目录 [train.py](correction/train.py)。需要 CUDA、项目输入和本地 archives/HAR_20261222_local/experiment_data 中的 reviewer_views、mechanism_motion_teacher_slim、independent_20261222 三个 tar.zst 包。脚本会覆盖预测和训练核对表。按批归一化的训练权重匹配目标改动量，重放 P、E 后逐值核对。每组首格 eager 为真，其他格未做此项额外检查。
