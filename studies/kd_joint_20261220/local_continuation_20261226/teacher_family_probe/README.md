# teacher_family_probe · 复现与文件说明

运行仅需毕业论文原本 `.venv`、原始开发数据、matched_cnn源代码与保存的body/mimic/capacity预测；原OAID包为用户已经下载的 `HAR_OAID_可观测增量辅助蒸馏_480模型完整复核.zip`，SHA-256 cf83ff978538eb9bb11de1fead99e7c57958d959c7e38dfd9944169563f4a2f8。当前目录独立新增，不改上一轮文件。

## 文件

- `replay/UCI`、`replay/MOT`：各6种子重放，完整每对排除折教师概率，seed对应fit日志，精确对角恢复比对JSON。
- `outputs/*_signals.npz`：48份 fold×seed严格嵌套投影。原始评价行、人员、类别、CNN/树实际概率差，族内与等能量族间投影，原OAID信号与已有三/六轴直接模仿响应。MOT保留真实trial/nonoverlap索引。未保存原始传感数据和任何新测试库。
- `outputs/family_summary.csv`：T2 全部、同人动作平均及组内、动静分层、MOT真实试次内，按人/类或人/窗等权，单次、seed均值、异种子稳定几何；包含有意义的原/投影能量和余弦，正向受试者/折/种子计数。主class all/within/trial_within另外同时重抽受试者和seed。 `family_people.csv.gz`：逐人统计。 `family_differences.csv`：相同CNN目标上的配对差，而非比较两个独立区间。
- `rescue_people_seed.csv.gz`、`rescue_summary.csv`：事后真实纠错机会，投影边际的方向及幅度，未改变任何预测。
- `T1_summary.csv`：唯一事后温度敏感性。
- `verification.json`：原始可读取开发数组的SHA-256（形状+dtype+连续字节），MOT原ZIP和实际窗口清单SHA，192历史概率数组逐位恢复与实际显式30种子对数学验证。数据完整身份不依赖旧报告。 `MANIFEST_SHA256.txt`：本目录全部成果散列。

## 复现

将本目录的脚本复制到同层级空目录（仍位于 `studies/kd_joint_20261220/local_continuation_20261226`），用原Python环境。旧保留目录不得覆盖。新目录第一次从原匹配代码重放老师（GPU）；其他步骤纯CPU，完整输出约定不重写已有文件。

```powershell
# 从同层级的空白复现目录运行。修改对应旧包实际位置。
$py='D:/Work/毕业论文/.venv/Scripts/python.exe'
$oaid='C:/Users/ASUS/Downloads/HAR_OAID_可观测增量辅助蒸馏_480模型完整复核.zip'
& $py -B replay_teachers.py
& $py -B project.py --oaid $oaid
& $py -B assess_family.py
& $py -B temperature_T1.py
& $py -B verify_replay.py
& $py -B make_figure.py
```

原GPU运行时 torch 2.7.1+cu126，NVIDIA RTX4060 Laptop；主重放共12组，每组约10–12秒，在确认GPU空闲后执行。GPU阶段完全结束才释放给其他任务，未同时启动别的GPU学生。跨平台GPU/BLAS数值差异可能触发严格断言；不要为了通过检验放宽判据或覆盖结果。历史教师输出及匹配原运行时间可查看各目录的replay JSON。原OAID首轮/重复轮包未被改写。整个诊断未训练学生、未读取官方UCI测试/独立外验。

报告 [00_教师族复核结论.md](00_教师族复核结论.md)。
