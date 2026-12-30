# 云端独立复审接续（2026-12-30）

来源固定 Git 提交 1f00449d249871ac436400f0b7d538d8f7fd22f2。原包 HAR_Review_1f00449d.zip 来自用户指定的 Downloads 文件；原始 ZIP 364,689 字节，SHA-256 27be73b466914f1622c3a6c774bafabda96ae5cbb764c06c3d4c1f5a98e6b2cd，18 成员 CRC 全部通过。将 18 个新编写或新派生小文件原样保存；按文件大小与 SHA-256 在既有 studies / archives 中扫描，未发现逐字节重复。原 ZIP 保留原位。不复制原始信号、旧权重或完整旧预测。

## 证据入口

- [云端原报告](HAR_Review_1f00449d.md)：原始推导、表和运行依赖。
- 跨宽度对照：[汇总](review/width.csv)、[逐人](review/width_person.csv)、[留一人敏感性](review/width_omit.csv)、[种子](review/width_seed.csv)、[代码](review/width.py)。使用既有 Stage 3 94 人，不等于外验或非劣检验。
- 自然近对分解：[近距结果](review/near_effects.csv)、[轮换表](review/orbit.csv)、[轮换汇总](review/orbit_mean.csv)、[代码](review/reframe.py)。近距主三库 62 人，沿用[旧模型汇总](../xai_new_20261230/natural_boundary_20261230/results/bootstrap.csv)；对同分和新增差量区间需另联合核查。
- 旧 MOT/UCI 交叉试验：[汇总](review/bridge.csv)、[种子](review/bridge_seed.csv)、[逐人](review/bridge_person.csv.gz)、[配对索引](review/bridge_pairs.csv.gz)、[代码](review/bridge.py)。41 人、3,818 近对；仅保存旧四臂的两种子，非独立确认。
- 对称监督构造：[审计](review/mirror/audit.csv)、[候选矩阵](review/mirror/candidates.npz)、[代码](review/mirror.py)。旧 MOT/UCI 64 组，两个替换矩阵彼此保持熵、峰值和加权列边际；并非各自与真实教师逐行熵相等。当前本地原三库方案的覆盖与学生成绩尚未验证。
- [此前三轮数据报告](../REPORT_20261230_三轮研究客观综合.md)与[六项可解释性导航](../xai_new_20261230/00_本地精简导入说明.md)维持不变。

## 复现边界

代码是来源快照，依赖原报告登记的旧预测、数据及项目模块；不同数据/协议不可拼成独立样本或统一成绩。此导入未执行包中脚本、未训练模型，也不新增正式研究结论。若需复跑，建议用隔离副本，保留此处原始证据。逐成员 SHA-256 见 [MANIFEST_SHA256.csv](MANIFEST_SHA256.csv)（仅列 18 个原包成员）。

## 后续本地独立复核（同日追加）

- [原始 logits 的竞争状态与概率分账](independent_pair_audit/README.md)：重放 325,864 个端点记录，联合人级区间、共同支持距离对照及留一敏感性；保留文献和历史桥接反例。
- [正反监督镜像构造在本地24格的实算核验](independent_mirror_audit/README.md)：原先未核验的本地 R33/R66 已逐格复验，记录共用四元组与中心偏移；未训练学生。
- [新增独立复算文件SHA256](INDEPENDENT_SHA256.csv)，原18成员清单仍不变。

- [历史桥接与跨容量独立复核](independent_bridge_audit/README.md)：原logits三状态流向、41人旧桥接竞争损失及94人跨容量修剪敏感性，包含代码和源哈希。
