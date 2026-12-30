# 新云端镜像干预设计：独立只读审计
输入 HAR_Intervention_1f00449d.zip，SHA256 50ee374b151d27acb4c17217932b5278b89b89742981a60242affeb76c08b6e8。原项目训练清单、人员折、输入包仅只读，不重新训练，不运行云端脚本，不复制权重或矩阵，不修改原研究和导航。
## 复现
python -B audit.py [原ZIP路径] [kd_joint_20261220根目录]
依赖 numpy/pandas/scipy。脚本输出到自身所在目录，CSV采用独占新建，重跑请复制脚本到独立空目录并明确指定根目录。默认ZIP用户原下载位置、根目录相对当前脚本。
## 指标及范围
matrix_audit.csv：12个源折的Plus/Minus约束复核、独立LP枚举中心最优解、原教师熵/峰最大偏移与TV、四元组一致性及每个原npz SHA。WISDM_1独立四元组不同但中心目标同值。reported_switch_weight和reported_squared_preference为来源记录，其他为独立计算。非负性、全局列、行和、熵、峰、谱、D和TV均经过断言。
actual_pi_audit.csv：24训练流重建实际权重，训练/验证折及人员、评价行标签核验；完整流float64/实际float32量化误差和逐批偏离（按批归一）。H公式仅适用于固定参数的同完整加权目标，不能据此保证每步梯度。
P6_anchor_person_seed.csv：逐人逐种子H(Plus−Minus), H(Plus−P6), H(Minus−P6), 错类读出AUC差，P6真实i/j AUC、真实i/j AUC差、全类准确率差。AUC/准确率为0–1比例差（非百分点），H是原logit差中差。fold/library汇总先在人内平均两种子再等人。
## 结果边界
12个镜像格数值约束最大误差5.55e-16，中心LP最优值复现误差≤6.25e-17，11/12四元组同。24训练流整体pi误差≤7.86e-15、f32≤6.16e-9，逐批偏离最大.2965。WISDM Plus−P6的H均值−2.448、Minus−P6 −3.203；36/36人Plus低于P6，Plus−Minus为较小下降。WISDM中心离原先验很远，不等于真实教师知识增强。三库P6选定真实i/j二类AUC分别99.8189%、99.9984%、99.9356%，该设计不是困难动作对的证据。没有R3±或C中心训练臂，不能识别六轴独有机制；没有CNN全局收敛证明。未重新训练。
