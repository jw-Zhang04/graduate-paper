# 同人跨随机种子收益稳定性（复算，无新增训练）
固定 GitHub 提交 `eb088521ff6c8e66fca0f6b0b15b7c3f4aba9294`。输入原文件不包含于此 ZIP；路径、下载 URL 及 SHA-256 在 source_manifest.json。原六种子 9101–9103/9201–9203 的逐人均值，与另一个学生种子 2027 配对。仅采用 Stage 3 method_specific_inner_selection 同宽方法各自选参的性能表；三库 AICOS/MOT/WISDM，94 人。固定机制训练不是这个检验对象。脚本验证 188 个 person×width 键一致；每个对照 94 人、12 个库×外折。

## 复算
Python 3 标准库即可：`python reproduce.py --out results`（从固定 GitHub 提交读取两文件），或 `python reproduce.py --root PATH_TO_validation_20261229 --out results`。检查 source_manifest.json 中的字节哈希。
- per_person_deltas.csv：五个预先列明的描述性对照 × 94 人，原始 ΔF1（百分点）及去掉各数据集×外折均值后的 Δ。最后两组为普通 CE 对照。
- summary_by_library.csv：按库统计相关性和完整九格符号计数。ALL_POOLED 是去各库×折平均值后、跨三库按**人池化**的相关，不是库等权。如果原始 Δ 绝对值≤1e-7，记为平；相关性基于未阈值化的差。
- 两个随机流组的预测来自同一人和同一折；新组仅单个种子。不存在独立外部人群，且不能从相关性推断因果。

## 客观结果及反例
- 25K SFixed6−Prior3：13 人两次均升，30 均降，47 方向相反，4 新种子持平。MOT 精确去折均值相关为 −0.239（Spearman −0.196），AICOS +0.354，WISDM +0.457（Spearman +0.219）。
- 25K SFixed6−Prior6：22 人两次均升，34 均降，34 反向，4 新种子持平。MOT 相关 −0.344，AICOS +0.730，WISDM +0.657。
- 6.8K Prior6−Prior3：32 均升，22 均降，39 反向，1 原六种子持平。MOT +0.207，AICOS +0.570，WISDM −0.240。
- 可见“谁从六轴监督受益”的稳定性依赖库及参照；单种子波动本身亦可造成反转。描述性拆解不证明额外陀螺仪信息转移，也不用于重新筛选外折候选或确定主方法。
- 方法学背景：D'Amour 等，Underspecification Presents Challenges for Credibility in Modern Machine Learning, JMLR 2022, https://www.jmlr.org/papers/v23/20-1335.html 。其讨论训练表现接近的模型可能在特定行为测试上不同，并非此 HAR 结果的直接证据。
