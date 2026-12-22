# 数据范围与复算顺序

[总审查](README.md) · [原始数据与许可](../../../data/README.md) · [分折与窗口](../selection/reproduce.md) · [AICOS-HAR](../independent_20261222/reproduce.md)

## 直接查数

| 问题 | 文件 | 筛选和计算 |
|---|---|---|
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

本批提交以结果表和关键留出预测为主。保留两库深度教师的参数、训练记录和评分，以及跨试次分析参照。原始传感器包、训练增强流、重复学生权重和训练完成标记留在本地。其他页面描述的这些路径为完整运行后的布局。直接查表不需要 GPU。完整重训需原始包、既有研究依赖与 CUDA，建议在单独副本操作，部分脚本会写回结果。

本轮环境为 Python 3.11、PyTorch 2.7.1+cu126、RTX 4060。以下是脚本依赖顺序，路径相对本目录。先按[原主表](../selection/reproduce.md)、[WISDM 教师](../stairs_control/reproduce.md)、[同步视图](../reviewer_20261222/views/README.md)生成输入与原始端点。旧版重排另见[原窗方案](../reviewer_20261222/assignment/README.md)。

1. 主比较依次运行 `fit_allocation.py`、`measure.py`、`response.py`、`common_state.py`、`summarize.py`、`outcomes.py`。动作分摊需要先有[四库动作表](../independent_20261222/actions.md)。
2. 换组用 `regroup/refit.py` 依次传 prepare、train、measure，再运行 `regroup/compare.py` 和 `outcomes.py regroup`。网络路径用 `path/pin.py` 和 `path/readout.py`。跨试次参照及诊断见[对应说明](transfer/README.md)。
3. MotionSense 深度教师在 motion_teacher 下依次用 residual.py、quality.py、students.py、students.py measure。路径实验用 students.py path。compare.py、compare.py path、cross.py、swap.py 依赖已生成的相应参照和模型。
4. 在 motion_teacher/choice 下依次运行 inner.py、train.py inner、choose.py、train.py outer、analyze.py。核对已锁定的选择，不按外测重选。
5. 四格补训用 `factorial/complete.py`，汇总用 `factorial/account.py`。前者重放旧端点并检查一致性，后者需要完整的本地运行文件。上面的只读示例可独立使用。

这些记录说明已完成实验的来源。整理发布时没有重新训练。
