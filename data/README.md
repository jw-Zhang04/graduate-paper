# 本地数据

## 本科 #112 视频数据

本地目录 `video_har/` 保存三库原包 `rlvs.zip`、`owf.zip`、`hockey.zip`。当前训练及评分按清单的 `dataset` 与 `index` 读取 `rlvs_full_rgb.npy`、`owf_rgb.npy`、`hockey_rgb.npy`；`rlvs_rgb.npy` 是先导子集缓存，旧实验和全量准备脚本仍引用它。素材组、折号、冻结权重和逐片预测在实验目录。[当前划分](../experiments/video_kd_pilot/grouped_v2/manifest.csv) · [实验索引](../docs/112_实验进展.md)

## 下载和存放

克隆仓库后，按实验需要下载 ZIP，保存至下表路径。Git 只跟踪本目录的说明；抽样清单、指标和图表随对应实验代码提交。

| 数据集 | 本地路径 | 官方来源及署名 | 许可 |
| --- | --- | --- | --- |
| UCI HAR | `data/UCI-HAR.zip` | [Reyes-Ortiz 等，UCI](https://doi.org/10.24432/C54S4K) | UCI 数据页标注 CC BY 4.0 |
| MotionSense | `data/MotionSense_A_DeviceMotion.zip` | [Malekzadeh 等，设备运动数据 ZIP](https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/A_DeviceMotion_data.zip) | [作者仓库的 MIT 许可](https://github.com/mmalekzadeh/motion-sense/blob/master/LICENSE) |
| WISDM 507 | `data/WISDM_507.zip`，内部以 `wisdm-dataset/raw/phone/` 存放原始流 | [Gary Weiss，UCI 数据页](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) | CC BY 4.0 |
| WISDM Activity Prediction v1.1 | `data/WISDM_ar_v1.1.tar.gz`，仅作冻结模型外部测试 | [Fordham 发布页](https://www.cis.fordham.edu/wisdm/dataset.php) · [原始下载](https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz) | 作者要求分享数据时保留 readme.txt。本仓库仅记录来源与处理方式 |
| KU-HAR v5 | 将 `1.Raw_time_domian_data.zip` 保存为 `data/KU-HAR_v5_raw.zip`，说明为 `data/KU-HAR_v5_description.txt` | [Nahid、Sikder、Rafi，Mendeley Data 第 5 版](https://data.mendeley.com/datasets/45f952y38r/5) | CC BY 4.0 |
| AICOS-HAR | 本机 `data/AICOS-HAR_24304932_leg.zip` 为 287 条候选记录的手机惯性子包。[切窗程序也接受完整原包](../studies/kd_joint_20261220/independent_20261222/reproduce.md) | [Barandas 等，Zenodo 24304932](https://zenodo.org/records/24304932) · [数据论文](https://doi.org/10.1038/s41597-026-08470-y) | CC BY 4.0，已筛选、重采样并按人重分折 |
| HARBox | 作者共享文件夹中的 `large_scale_HARBox.zip` 本地存为 `data/HARBox.zip`，按[五类窗口、重复来源和分人规则](../studies/kd_joint_20261220/harbox_20261222/cohort.md)整理 | [Ouyang 等，ClusterFL](https://doi.org/10.1145/3458864.3467681) · [作者下载说明](https://github.com/xmouyang/FL-Datasets-for-HAR#download) | 作者限非商业学术研究。原始传感器记录本地保存 |
| PAMAP2 | `data/PAMAP2_Dataset.zip` | [Reiss 与 Stricker，原始 ZIP](https://archive.ics.uci.edu/ml/machine-learning-databases/00231/PAMAP2_Dataset.zip) | [UCI 数据页，CC BY 4.0](https://doi.org/10.24432/C5NW2H) |
| REALDISP | `data/REALDISP.zip` | [Banos、Toth、Amft，UCI 原包](https://archive.ics.uci.edu/static/public/305/realdisp+activity+recognition+dataset.zip) · [第三阶段切窗与复现](../studies/kd_joint_20261220/phase3/REPRODUCE.md) | [UCI 数据页，CC BY 4.0](https://doi.org/10.24432/C5GP6D) |
| OPPORTUNITY | `data/OPPORTUNITY.zip` | [Roggen 等，UCI](https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition) | UCI 数据页标注 CC BY 4.0 |

### GitHub 数据快照约定

四个原始 ZIP 已发布到 [datasets-v1](https://github.com/Sparkling-Flames/graduate-paper/releases/tag/datasets-v1)。压缩包作为 Release 附件独立存放。按需下载：

[UCI-HAR.zip](https://github.com/Sparkling-Flames/graduate-paper/releases/download/datasets-v1/UCI-HAR.zip) · [MotionSense_A_DeviceMotion.zip](https://github.com/Sparkling-Flames/graduate-paper/releases/download/datasets-v1/MotionSense_A_DeviceMotion.zip) · [PAMAP2_Dataset.zip](https://github.com/Sparkling-Flames/graduate-paper/releases/download/datasets-v1/PAMAP2_Dataset.zip) · [OPPORTUNITY.zip](https://github.com/Sparkling-Flames/graduate-paper/releases/download/datasets-v1/OPPORTUNITY.zip)

在云端安装 GitHub CLI 后，从仓库根目录执行下列命令即可将四个附件保存到本地数据目录。对于私有仓库，先使用具备读取权限的账户登录，或配置相应的环境变量 `GH_TOKEN`。

```sh
gh release download datasets-v1 --repo Sparkling-Flames/graduate-paper --pattern "*.zip" --dir data
```

只需要一套数据时，将 `*.zip` 替换为上表对应的文件名。UCI HAR 的解压步骤见下节，其他三个 ZIP 可由对应实验脚本直接读取。后续如替换数据包，使用新标签以保留旧实验引用的版本。

## UCI HAR 解压说明

[UCI HAR 官方下载页](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) 提供原始归档。外层 ZIP 内含 `UCI HAR Dataset.zip`。本机已将训练集和元数据展开到 `data/UCI HAR Dataset/`，供 [first_window.py](../examples/first_window.py) 读取。重新准备时，从内层 ZIP 提取 `train/` 及数据集顶层的说明文件到同一位置。

11 月 26 日 UCI CNN 实验使用快照中的训练缓存。MotionSense 使用独立的数据准备流程，见[原始复现说明](../studies/har_cnn_20261126/README.md)。

## 视频蒸馏先导数据

`data/video_har/` 单独保留公开短视频包与本机解码缓存。冰球库的 `hockey.zip` 已完整下载，含 1,000 条视频，下载地址中项目名拼作 `hockey-fight-vidoes`。RLVS 发布包的两套目录对应相同的 2,000 个视频，本地的 `rlvs.zip.part` 和 `rlvs_directory.bin` 支持续传。12 月 2 日的实验使用从完整成员中预先选定的 1,328 条，两个类别各 664 条。取得全包后也可按保存的编号复现本轮。每个视频来源各自划分和评分。[RLVS 下载页](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) · [Hockey Fight 下载页](https://www.kaggle.com/datasets/yassershrief/hockey-fight-vidoes) · [视频实验与复现命令](../experiments/video_kd_pilot/README.md)

## UCI HAR 的两套候选补充数据

| 本地文件 | 数据内容 | 官方来源 |
| --- | --- | --- |
| `MotionSense_A_DeviceMotion.zip` | 24 人，15 个试次，按试次和人员组织的 360 个活动 CSV。原实验输入文件名为 `MotionSense_A_DeviceMotion.zip`。 | [作者仓库](https://github.com/mmalekzadeh/motion-sense) · [作者下载包](https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/A_DeviceMotion_data.zip) |
| `PAMAP2_Dataset.zip` | 原始可穿戴传感器记录。标准活动位于 `PAMAP2_Dataset/Protocol/`，可选活动另存于 `Optional/`。 | [UCI 数据说明](https://doi.org/10.24432/C5NW2H) · [官方下载包](https://archive.ics.uci.edu/ml/machine-learning-databases/00231/PAMAP2_Dataset.zip) |

[会议简报](../docs/MotionSense_and_PAMAP2_comparison.pdf)中的五类窗口数沿用既有开发划分。UCI 统计官方训练文件中除验证人员 3、28、29、30 及活动 6（躺卧）外的行；MotionSense 在[试次清单](../studies/har_cnn_20261126/research/round5/motionsense_experiments/data/trial_manifest.csv)中过滤 `split=train` 并去除 `jogging` 后汇总 `windows`。这两项均按 128 个采样点切窗，相邻窗口重叠 50%。

PAMAP2 的 9 份标准协议记录中，101–108 号均有坐、站、行走、上楼、下楼五类标签（活动编号 2、3、4、12、13）；109 号仅有过渡和跳绳记录。因此按这五类活动扩充训练时，标准协议可用人员为 8 人。
