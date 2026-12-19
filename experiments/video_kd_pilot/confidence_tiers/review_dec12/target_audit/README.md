# 训练时改变了哪些教师目标

**原包完成目标核验，本地另完成两个混合条件的训练和评分。** [实测和局限](../LOCAL_REVIEW.md) · [训练前记录](../protocol.md)。基础版本为 `f91848d`。只使用已反复分析的 RLVS 开发池。下文的「低档」指折内、同类训练片中，教师在原图和翻转图上的 T=2 真类概率均值较低的一半。5,544 个训练视图的真类概率最小值仍有 0.6442。此处的低档不能等同于教师错判或学生难例。

## 复算结果

四个外折合计 2,772 个训练成员。924 片每片出现三次，231 片在其三次训练归属中换过档。原图、翻转图等权。随机供体汇总三张映射的分子和分母。每个对照都以精确配对为参照。

| 换成的目标 | 低档占目标绝对差之和 | 低档占目标平方差之和 |
|---|---:|---:|
| 同档其他片均值 | 90.00% | 98.69% |
| 同档随机另一片 | 90.19% | 98.72% |
| 同档内按 CE 难度分配 | 89.57% | 98.55% |
| 仅限同类随机另一片 | 63.23% | 64.32% |

精确对均值时，低档 1,385 个训练成员的真类概率平均 0.9124，平均绝对变化 0.05026。高档 1,387 个成员的真类概率平均 0.9926，平均绝对变化 0.00558。高档已接近概率上限。四折低档平方差占比在 98.08% 至 99.01% 之间。按片将三次训练归属的平方差相加，再从高到低累加，前 69 片达到总量的一半。

令一条视图的暴力类目标概率之差为 $d=q_{精确}-q_{对照}$。固定学生输出时，单样本蒸馏损失对学生暴力类 logit 的导数之差为 $-λT d$，这里 $λT=1$。硬标签项抵消。实际批均值还需除以批大小。源实现见仓库根目录下的 `studies/har_cnn_20261126/research/round5/cnn_experiments/run_cnn.py` 的 `loss_terms` 和 `experiments/video_kd_pilot/train.py` 的 `fit`。**平方差占比不能解释为最终参数梯度、AUC 收益或纠错数的贡献比例。**

按 `train.py` 的三种子、30 轮顺序和翻转规则重建 249,480 次抽样，低档占逐次平方差的 98.69%。先除以实际批大小再平方为 98.71%。折 1 有 705 个训练成员，每轮最后一批仅一片，按后一种口径，这些单片批占该折的 50.02% 至 66.27%。这是对归一化系数的敏感性核查。模型参数更新还取决于网络雅可比矩阵、批内合成与优化器。

双视图平方差均值可精确分为两视图平均差的平方与两视图半差的平方。在每个外折、真类、档位、映射内，再把平均差分为单元均值、各素材组相对单元均值的偏差、片相对本组均值的偏差。精确减同档均值时，四部分依次为 0%、20.99%、58.54%、20.47%，最后一项为视图半差。组间部分会吸收有限样本波动。若同一单元的短片可在素材组间交换，在每个单元固定组大小随机重排，组间期望占中心化平方和的 $(k-1)/(n-1)$，其中 $k$ 为组数，$n$ 为片数。各单元折算到全体总平方和的基准是 12.98%。此分解描述目标分布，未识别具体视觉线索或其因果效应。

## 两个互补条件

| 条件 | 低档目标 | 高档目标 | 状态 |
|---|---|---|---|
| `mean` | 同档均值 | 同档均值 | 已归档 |
| `low_exact` | 精确 | 同档均值 | 已训练 12 个 |
| `high_exact` | 同档均值 | 精确 | 已训练 12 个 |
| `kd` | 精确 | 精确 | 已归档 |

同档均值对每片排除自身，按同一折、真类、档位和视图取其他片的暴力类概率均值。它与含自身的均值平均只差 0.000166。每个单元两臂均保留原始概率均值。清单内 `*_raw` 和 `*_flip` 为温度缩放前的二分类 logit 差，训练时按原实现还原为一对相反的半差。清单回读的 float32 差值逐项与来源一致。两臂概率逐项之和与精确加均值的最大差为 2.22×10⁻¹⁶。

建议在查看新结果前固定唯一主比较为 `low_exact − high_exact` 的折外 ROC-AUC。这也等于两个因子主效应之差。同步报告四个简单效应及交互 `kd − low_exact − high_exact + mean`，按折与种子分列。低档臂若占优，支持在当前目标分布下优先保留低档精度。**这两臂保留精确值的片数接近，但目标变动幅度相差很大，无法把差异单独归于低档身份。** 要声称低档保留已足够，还需事前给出可辩护的非劣界并检验相对 `kd` 的差值。区间含零不足以证明等效。

评分复用 `confidence_tiers/analyze.py`，先逐模型计算，再等权平均折与种子。折内以素材组为单位配对重抽，原包默认 2,000 次，本地互补实验按协议使用 20,000 次，仅保留各折均有两类的抽样。区间条件于已训练的各模型。另以每轮最大绝对偏差给九个 AUC 对比计算共同宽度的 95% 区间。默认严格大于 0.5 判为暴力，纠错数按片和种子计次。macro-F1 单位为百分点，AUC、召回率为 0 至 1 标度，NLL 越小越好。

## 运行方式

在仓库根目录执行。不要使用 Python 的 `-O` 选项。CPU 核验依赖 NumPy、pandas、SciPy、scikit-learn 与 threadpoolctl。

```bash
python -B experiments/video_kd_pilot/confidence_tiers/review_dec12/target_audit/target_structure.py --repo . --out target_check
python -B experiments/video_kd_pilot/confidence_tiers/review_dec12/target_audit/hybrid_targets.py --repo . --out hybrid_plans
python -B experiments/video_kd_pilot/confidence_tiers/review_dec12/target_audit/compare_hybrids.py --repo .
```

第二条命令若指定随附清单所在目录，会核验已有清单。第三条只复算精确和均值两组归档预测，已与 24 个模型的逐模型指标核对。配对统计另用原两组重复作为临时输入，验证零效应与等式后删除测试文件。

下列命令可从零复现本地 GPU 训练和后续评分。需要原仓库 GPU 环境、`data/video_har/rlvs_full_rgb.npy`、归档权重和训练曲线。使用新的运行目录和评分目录。若精确与均值任一锚点在折 0、种子 20261121 的第 30 轮权重或前 30 轮曲线未复现，入口会停止。这时应在同一后端重做参照，避免和历史结果直接混比。通过后运行 2 臂 × 4 折 × 3 种子，均用训练片重估 BatchNorm，固定第 30 轮评分。

```bash
python -B experiments/video_kd_pilot/confidence_tiers/review_dec12/target_audit/hybrid_targets.py --repo . --out hybrid_plans --train --runs hybrid_runs
python -B experiments/video_kd_pilot/confidence_tiers/review_dec12/target_audit/compare_hybrids.py --repo . --runs hybrid_runs --out hybrid_scores --draws 20000
```

归档中的 `target_overall.csv`、`target_by_*.csv` 和 `target_low_share_by_fold.csv` 可追溯整体与子组。抽样敏感性见 `target_exposure_replay.csv`，换档与集中度见 `tier_stability_exact_vs_mean.csv`、`exact_vs_mean_by_clip.csv` 和 `target_scope.json`。四张 `hybrid_fold*.csv` 及 `hybrid_cpu_checks.json` 只记录目标和检查结果。
