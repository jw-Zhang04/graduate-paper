# Prior6 云端返回包｜本地精简入口

2026-12-30。此目录是便于研究的**精简工作副本**，不是原包完整解压。原始 ZIP 独立归档，下载原件也仍保留。

- [云端原说明](README.md) · [PDF 报告](report.pdf) · [原始实验规划](plan.txt) · [原 ZIP](../../../../archives/HAR_20261230/cloud/HAR_Prior6_f41de097_20261230.zip) · [全量成员校验与存放清单](IMPORT_manifest.csv)。
- [模型与方法水平](results/levels.csv) · [主要配对差值](results/contrasts.csv) · [逐人成绩](results/subjects.csv) · [折级](results/by_fold.csv) · [种子级](results/by_seed.csv) · [逐人配对差值](results/contrast_subject.csv) · [纠正/破坏](results/flips_means.csv)。
- 机制核查：[矩阵设计](results/design_all.csv) · [配平熵](results/entropy_all.csv) · [训练时序](results/trace_all.csv) · [重复性](results/replicas_all.csv) · [中心互换](results/swap_all.csv) · [尺度](results/scale_all.csv) · [全相位对照](results/null_all.csv) · [数值检查](results/checks.txt)。其中 swap_all、scale_all、null_all 是本地无损拼接各自 16 个原分片的 CSV，首列 source_member 标记原文件；其余汇总保持原字节不变。
- [迁移适配器](code/transfer.py) 及 [矩阵](code/factors.py)、[熵函数](code/entropy_math.py) 等 15 份云端源码和 [历史锚点](ref/anchors.csv)、[训练侧先验](ref/priors.csv) 全部原样保留。不要在当前四库无条件使用历史中心。

## 数据归属与独立校验

云端说明引用项目快照 `f41de0972451281b56252a378e19c01a8b932f59`；新结果来自历史版本 `09ee5c70591d6eecdbe975f1d6202f48ea5dca13` 的 600 步 CPU 流程。MotionSense 24 人 / 10,709 个留出窗，UCI 开发子集 17 人 / 5,902 个留出窗。这是两个开发库，不是四库正式重训或独立外验；云端说明记载未使用 UCI 官方测试集。仅凭输出不能证明训练过程。

导入时未执行包内代码。通过独立实现读取每库 424 组 logits，依折内评分顺序与真值、人员逐行配对。两种子的人员及标签数组相同，四个外折人员不重叠。848 份输出有 4,346 条新增逐人记录，重算宏 F1 最大绝对差 < 4.3×10⁻¹⁴ 个百分点，准确率和 Top-2 完全相同，NLL 最大绝对差 < 2.3×10⁻¹⁶。新记录加 656 条历史锚点，键的多重集合匹配汇总的 5,002 行。这里未重训，也不作科学优劣判断。

## 原件与恢复

全原包 `HAR_Prior6_f41de097_20261230.zip` 共 41,647,945 字节，1,883 个常规文件，解压合计 44,657,725 字节，SHA-256：

```
cac9680a19275e039c5b2937c48bf4977f6b7f35fcc1a87130c050f47f5cb48a
```

活动目录保留 40 个原包成员（4,065,541 字节），另有 3 张本地拼接表、本入口和清单。只撤下与原 ZIP 逐字节哈希核对一致的 1,843 个解包副本（40,592,184 字节）：重复 HTML、两库逐窗 logits、by_run/detail/design/entropy/replicas/null/scale/swap/trace 各目录的碎片。原始 ZIP 完整保留，未删除独有研究数据。清单的 storage 列标明 `active+archive` 或 `archive_only`；记录内的 CRC32 和 SHA-256 均为原始包成员。归档、下载源的 SHA-256 和 ZIP CRC 均核对通过；这证明本地一致性，不等于发行者签名。

云端 README 的完整目录、逐窗核验和重新生成图表说明针对原包，直接在当前精简副本运行会缺文件，且汇总脚本可能覆盖结果。若需逐窗复核或执行旧版代码，请把原 ZIP 解压到**新的空目录**，保留所有内部路径。例如在本目录打开 PowerShell：

```powershell
if (Test-Path -LiteralPath '../cloud_20261230_full_replay') { throw '目标已存在，请另选空目录' }
Expand-Archive -LiteralPath '../../../../archives/HAR_20261230/cloud/HAR_Prior6_f41de097_20261230.zip' -DestinationPath '../cloud_20261230_full_replay'
```

不要覆盖本精简副本或同级新实验，源 ZIP 中数据不混入四库新实验。
