# 从知识蒸馏到多模态评价，回溯与新增试验

2026-12-20。程序与新结果来自独立分析，未改动原仓库。本包附所有核心预测与新算出的表，不附原始传感器数据或仓库原文件。新拟合只使用 USC-HAD 最初开发池，历史手机数据没有被重训。未使用 USC-HAD 的第 4、5 个试次。

## 先看哪些表

| 对应问题 | 路径与含义 |
|---|---|
| 最初跨部位实验 | history_pam_original.csv 的 84 个上楼窗。history_wrist.csv 的六种留人配置。infer_delta 为三部位推理比单腕直接训练，kd_delta 为多部位教师所教单腕学生比硬标签，extra_teacher_effect 为保持学生和损失不变只换教师 |
| 分窗与单位 | history_siblings.csv、history_old_selection.csv、history_new_paired.csv 与 history_new_gaps.csv。历史实验和现行稿的录制、候选和选型协议不同 |
| 回补与来源 | history_class_association.csv 的 Spearman 相关用“回补减去均值”的纯动作类 F1 差与“去均值的同源收益减 RMS 的同源收益”比较。只按类做描述，未当作独立人群样本 |
| 三段干预 A | targets.csv 给学生训练窗提供的目标与真值相符程度，students.csv 为未见人员表现，contrasts.csv 提供逐项重抽。先筛选 student=linear、pre=center、teacher=center、target=wide_own、route=exact、contrast=own-other |
| 目标变化 A | source_target_means.csv 的 mix_tv 是一半硬标签一半蒸馏概率混合后两个目标分布的平均总变差距离，d_mixed_p 是真类概率的平均变化。exact_exchange_28.csv 为师生处理一致时精确对应减另次供体 |
| 完整配对 B | natural_teacher.csv 区分学生训练窗打分、测试人的集成教师和单模型平均。natural_student.csv 区分模型、学生输入、教师传感器、真类与非真类来源、温度。natural_contrasts.csv 每行都用 RMS 教师减去均值教师，学生固定。F1 正值更好，NLL 和 Brier 负值更好 |
| B 的逐类与逐窗 | natural_classes.csv、natural_class_groups.csv 汇总各类与姿态组。natural_paths.csv 的五行 count 相加为 990，contribution 相加为全体 NLL 差。上下文中所有负对数均取自然对数 |
| 两个标量温度诊断 | paired_calibration.csv 对应 A 的精确与同人同类交换。natural_calibration_delta.csv 对应 B 的 RMS 教师减去均值教师。两者都用 12 人训练，另两人互为校准和测试角色 |
| 本科视频对照 | history_video.csv 用 AUC 百分点。四折等权，交换减硬标签为两个同折差的差。不与 HAR 的宏 F1 合并 |

## 复算与运行

已测试 Linux、Python 3.12.16。原始数据重训和学生重训使用 Linux fork 进程池。以下命令在解压目录执行，重算会覆盖同名输出。建议保留原始压缩包。默认无需 GPU。

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python scores.py
python -c "from natural_students import evaluate_predictions; evaluate_predictions()"
python insights.py
python paths.py
python check.py
```

以上使用包内预测，不访问网络。与原始结果比较时允许浮点数的末位误差。仅重跑追加温度分析可在相同环境执行 python pair_scores.py 和 python natural_calibration.py。

从官方数据开始完全重训则依次执行以下命令。raw.py 下载并校验[官方 USC-HAD 压缩包](https://sipi.usc.edu/had/USC-HAD.zip)，也可提前放到脚本旁。更换 Python 或依赖版本可能影响计算。

```bash
export OPENBLAS_NUM_THREADS=1
python teachers.py
python students.py --t2
python scores.py
python pair_teachers.py
python pair_scores.py
python natural_teachers.py
python natural_students.py
python natural_teachers.py --pairs
python natural_calibration.py
python insights.py
python paths.py
python check.py
```

历史表用 sources.json 列出的固定提交。可将两个独立的检出根目录依次传给 history.py，也可在网络与权限允许时无参数运行，用 GitHub 原始链接读取。程序会优先读取已生成的 sources 缓存。

```bash
python history.py /path/to/main_checkout /path/to/journal_checkout
```

- [本科提交 f91848d4](https://github.com/jw-Zhang04/graduate-paper/tree/f91848d4d0a91082a056c484e0c45fc9342c5f92)
- [期刊提交 d6006439](https://github.com/jw-Zhang04/graduate-paper/tree/d6006439596ff2e131fdbb0ae03f39bb9699617c)
- [数据与引用](https://sipi.usc.edu/had/)。Mi Zhang and Alexander A. Sawchuk (2012). USC-HAD: A Daily Activity Dataset for Ubiquitous Activity Recognition Using Wearable Sensors. ACM UbiComp Workshop on Situation, Activity and Goal Awareness. [官方 PDF](https://sipi.usc.edu/had/mi_ubicomp_sagaware12.pdf)

## 如何阅读实验

1. protocol.md 为先导 A 的拟合前约定，已经知道早期研究结果。followup.md、natural_plan.md、natural_calibration.md 依次记录事后的检验。研究均未独立预注册，未另行招募或取得独立样本。
2. A 的上下文被人为交换。自然原位 natural 与扩窗 wide 的称呼只指时序位置。B 的 natural_ 文件全部保留原始动作和陀螺仪配对。B 的学生软目标始终由没有看过该整段试次的模型产生。B 改变了训练规模，不能直接用 B 减 A 归因于配对。
3. A 的 teach.npz 有训练概率，排除的外层人对应位置为 0。B 的 natural_targets.npz 每折的 p 在其余人上为交叉预测，在测试人上为外层模型集成预测。训练代码只在其余人索引取软标签。individual 保存每位测试人对应的 9 份预测。数组用户和类别从 0 编号，数表中人从 1 开始，0 表示合并计分，类别按原数据顺序从 0 开始。学生预测各行由 names 唯一命名。
4. 宏 F1 在每人上固定 12 类、零分母记 0，按人等权。学生表同时提供仅观察类、合并窗指标。负对数似然按人内样本平均再按人等权。Brier 为全类别概率与独热真值的平方误差之和。区间为固定训练预测下按人配对重抽 20,000 次的逐项百分位区间，不包含重训和方向探索不确定性。外折训练人员交叠。
5. 自然配对核心 16 格为两种教师输入（纯加速度、加速度及陀螺仪）× 两种学生预处理 × 两种学生模型 × 两种温度。任何一格内部只切换教师加速度预处理。natural_descriptive_16.csv 先逐人等权平均 16 格，再对人重抽。结果只对该菜单有意义。人工混合真类概率、剩余类比例及均匀剩余类的实验不在这 16 格中。
6. 额外的温度校准优化预测的标量逆温度，不会改变类别 argmax。训练时的蒸馏温度和测试时的温度校准是两种操作。NLL 变低不能单独证明校准改善，也不保证少犯错。

