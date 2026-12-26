# HAR 研究数据缓存清单（2026-12-26）

## 已核对并确认的版本
- GitHub: https://github.com/jw-Zhang04/graduate-paper
- 本机及云端检出的提交：`516851f7311570dfa83b247d9be774a08496a41d`（冻结基线 f2c0bfde 未被改写；516851f7 为研究资料整理提交）。
- 云端已建立独立稀疏 checkout：`har_journal_20261226/repo`，只作探索，不向远端推送。
- 私有 Library 文件夹：[HAR_研究缓存_20261226](https://chatgpt.com/library/d/6b2eafe0b9048191b607a7bbbd6dd200)
- 三份核心数据已从电脑上传至私人资料库，云端实际下载，字节数一致并逐一 SHA-256 与本地计算相同；本机无需继续在线。

| 文件 | 字节 | SHA-256 | 已缓存 |
|---|---:|---|---|
| UCI-HAR.zip | 61005872 | c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031 | 确认，库内 data |
| MotionSense_A_DeviceMotion.zip | 73696396 | bc632abddbb1e92db31daa7b740710bc8f756f90febE385e6f1dc32ff8d92285 | 确认，库内 data |
| KU-HAR_v5_raw.zip | 197363508 | 53f8887a0481518f948ce0181f7a0025c5af4b85481dddd4fface0482e4b62dd | 确认，库内 data |
| HAR_Math_f2c0bfde.zip | 41736952 | 5bf8cf5f32dc9689ac01d650fa4d266d53f18f68eccbb1586e4ddcb6a5ed0bd4 | 确认，库内 review_20261226；大小相符，等进一步云端 SHA 核验 |
| AICOS-HAR_24304932_leg.zip | 63108564 | ac920505f76a2bfa096c08d8a62d78a980de71d0a7caf58a9924f6c2ba644a73 | 本地筛选子包; 电脑断开导致补充上传失败；不用于当前核心计划 |
| WISDM_507.zip | 309713877 | 1cf32e8d3a0ecc101bd299fba22545273dcB7de1c9565e0b7844abdfbc6b1695 | 尚未缓存；可从 UCI 数据页复取原发布 |
| HARTH.zip | 310795012 | 2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a | 尚未缓存；云端数学归档含现成实验预测/混淆统计，不需要立即重复下载 |

SHA-256 大小写不影响匹配。恢复时优先使用资料库内精确原包，必要时对照官方版本：
- [UCI HAR 数据集及许可](https://doi.org/10.24432/C54S4K)
- [MotionSense 原作者与许可](https://github.com/mmalekzadeh/motion-sense)
- [KU-HAR v5 原数据与 CC BY](https://data.mendeley.com/datasets/45f952y38r/5)，选择 1.Raw_time_domian_data.zip
- [仓库数据 Release](https://github.com/jw-Zhang04/graduate-paper/releases/tag/datasets-v1)
- [AICOS-HAR 完整原发布](https://zenodo.org/records/24304932)（筛选规则由仓库代码/清单恢复）
- [WISDM 507](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset)
- 其他许可/来源、数据目录约定，见缓存 data/README.md；保留原数据署名，不公开转发筛选个人数据。

## UCI 安全实验边界
官方训练部分 21 人内仅探索原拟合 17 人、5902 窗；原验证 3/28/29/30 排除；官方测试9人曾在2026-12-01正式测试（研究者已经看过结果），不能当作未接触的盲测。当前云端仅从双层 ZIP 解压训练目录，不读 test 资料、不做跨源合并。新研究需明确是已知开发集的第三库复验。

## 已缓存的新材料
review_20261226 下保留 HAR_Math 原始压缩包、审查文字、README、audit.py、uci.py、projection.csv、trees.csv、CONTRIBUTIONS.md、HANDOFF.md。完整的 22 文件整理目录可由 516851f7 取回。此前 dot 的报告和两个复现实验 ZIP 已保留于私人资料库，新的复核实验则放在关键缓存中。

