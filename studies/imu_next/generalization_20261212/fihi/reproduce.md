# FiHi 数据来源与复算

[外验结果](README.md) · [原始约定](protocol.md) · [拟合前方向复审与修订](../direction_review.md) · [特征行对齐](alignment.md) · [外层选型约定](selection_protocol.md) · [整个期刊研究的复算入口](../reproduce.md)

2026-12-13 聚焦同源声音对加速度两种处理的分差和留人选型的影响。原协议中的六人训练分配已暂停。下列步骤只执行声音来源与选型，二者独立训练和计分。交叉换音不进入内选和外层。

## 数据

使用 Yang 等发布的 [FiHi v2 记录](https://zenodo.org/records/15347282)，数据 DOI 为 [10.5281/zenodo.15347282](https://doi.org/10.5281/zenodo.15347282)，许可为 CC BY 4.0。原采集和方法请引 [Yang、Zhang、Li、Huang、Hu、Lin，IEEE Transactions on Instrumentation and Measurement，2025，74，1–20](https://doi.org/10.1109/TIM.2025.3565250)。[作者代码](https://github.com/zjutcs/FiHi)用于核对字段与分窗设定。本项用自行编写的分配、特征与分类程序，未加载作者模型。

处理包为 `Processed_data.zip`。只读取 `IMU/processed_IMU.csv` 和 `Audio/processed_audio_20k-96k.csv` 两个文件，分别为 49,669,153 和 2,019,749,191 个压缩字节。未取原始声音或 8–96 kHz 表。脚本从官方记录用 HTTP Range 读取压缩目录和指定数据，使用本机 `D:\Work\毕业论文\data\FiHi_v2` 下的 `.deflate` 压缩流和 `.ranges` 进度记录。续传时保留这两类对应文件。只有全部区间齐全、长度相符、解压自然结束，才完成来源读取。未压缩 CSV 按块解析，不永久另存大表。中央段和特征矩阵另存于相同本机目录。

## 同一环境的命令

从[上级目录](../reproduce.md)运行，沿用其中的 Python 和单线程环境设置。读取两份 CSV 另用 PyArrow 14.0.2。使用 `-B` 不产生 Python 字节码缓存。不要使用禁用断言的优化参数。只有第一条在没有本地缓存时需要联网。若研究复查只重算计分，直接跳到最后一组。分段明细和内层选型若已存在，应当与再次生成的值相同。拟合脚本会重写同名结果。

```powershell
& $py -X utf8 -B fihi/fetch.py
& $py -X utf8 -B fihi/inventory.py all
& $py -X utf8 -B fihi/prepare_fihi.py
& $py -X utf8 -B fihi/fit.py movement --jobs 7
& $py -X utf8 -B fihi/report.py
& $py -X utf8 -B fihi/choice_fit.py inner --jobs 7
& $py -X utf8 -B fihi/choose.py select
& $py -X utf8 -B fihi/choice_fit.py outer --jobs 7
& $py -X utf8 -B fihi/choose.py score
```

## 独立复算与主图

在上面的两阶段拟合完成后运行。核对脚本从预测独立计算三个分差的同时范围、逐折重算五种选择以及终训路由。另用相同特征重新拟合每个阶段首个种子的指定模型，逐窗检查训练试次、声音供体、两名内外留出者的角色和外层预测。此步骤需要本机特征缓存。绘图从本目录与手机研究的 CSV 读取结果。

```powershell
& $py -X utf8 -B fihi/verify_fihi.py
& $py -X utf8 -B fihi/figure.py
```

## 仅复核预测和选择

```powershell
& $py -X utf8 -B fihi/report.py
& $py -X utf8 -B fihi/choose.py score
```

- `movement.npz` 的 pred 依次为动作和声音的来源组合（AA、BB、BA）、加速度处理、声谱位置、模型种子、录制与首尾窗。A 的中窗参与拟合，B 整次不参与，两次录制轮换。两个位置和三种配对共享一套已拟合的模型。BA 的 donor 列是同人同类另一次录制的 record 编号。A 和 B 均对侧别一一匹配。
- `move_effects.csv` 中 AA_move、net、fixed_B 对应 ΔAA、E、S，各自以 raw 减 center 计算，正值表示向保留原值的方向改变。共享量按发布表行数计算。表中 simultaneous_lo、simultaneous_hi 同时覆盖三项宏 F1 对比。
- `inner.npz` 的 pred 依次为选法、加速度处理、外折、内选种子、录制、首尾窗。每折的外层测试人对应行固定为 −1，不进入计分或重抽。D 复用同一对留出人的内层拟合时，只读取当前内层验证人对应预测。外层自然窗的 `outer.npz` 依次为处理、终训种子、录制和窗位。五种决定若在某折选中相同处理，就共用该折相同的终训预测。
- 记录表的 person 由公开编号去除录制次序后减去 1,000，trial 为末两位。首个外折对应 person 1。record 从 0 起按人、动作、试次排序。原文件中的 block 是连续块的次序，offset 为该块在对应原表中的行起点，start 为窗在该块内的相对起点，均从 0 计，表头不计行数。
