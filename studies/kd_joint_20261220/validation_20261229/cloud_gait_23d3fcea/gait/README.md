# 复跑与资料索引

这是独立的增量实验目录。仓库基准为 [23d3fcea 的双线研究](https://github.com/jw-Zhang04/graduate-paper/tree/23d3fcea61ca9882d6c67ad50fe2a6a824fbffc5/studies/kd_joint_20261220/validation_20261229)。没有改原仓库。结果解释见压缩包根目录的 HAR_Gait_23d3fcea.md。全部为源端开发研究。

## 复现

已有输出可直接阅读。查看复算结果不需要运行代码。若要复跑，使用单独工作副本，以免覆盖本目录派生结果。

1. 在仓库上述提交的副本根目录放 gait/ 和前一轮 HAR_Intervention_1f00449d.zip 解出的 investigation/。后者的 prepare.py、results/runs/ 下原 P3/P6/M3/M6 的 pt、npz 和每折配方为依赖。原 ZIP 的 SHA256 为 50ee374b151d27acb4c17217932b5278b89b89742981a60242affeb76c08b6e8。GitHub 只收录了精简副本，不含全部历史权重。HAR_PRIOR 也可指定该 investigation 目录的绝对路径。
2. 旧的 data 目录或 HAR_DATA 存在原包即可，四个数据包的文件名与散列在前包 investigation/results/release.csv。采用其 prepare.get 读取四库源折的 2 秒同步物理窗。无原数据或不希望重训时可直接看 CSV 与归档预测。若另设 HAR_REPO，需指向仓库根。保留已有原始包及历史归档，不覆盖旧工作。
3. 实测环境为 Linux CPU、Python 3.12.16、PyTorch 2.7.1+cpu、NumPy 2.3.5、SciPy 1.17.0、pandas 2.2.3、scikit-learn 1.8.0。安装依赖后在 Bash 中执行以下命令。多进程使用 fork，建议 Linux 或 WSL，资源不足时把 HAR_JOBS 设为 1。打开历史数据前先确认使用与原协议相符。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HAR_JOBS=3
python investigation/prepare.py
python gait/train_controls.py
python gait/train_s.py
python gait/phase.py
python gait/evaluate.py
python gait/probes.py
python gait/score.py
python gait/aicos_check.py
python gait/separate.py
python gait/natural.py
python gait/checks.py
```

需要复用发布结果时，可在已有源清单与同一环境下从 checks.py 开始核验，无需再训练。跨硬件或库版本的精确漂移可能触发复跑断言。使用 CPU 确定性设置。原始输入和增强缓存不入包，phase.py 生成临时 cache，可重建。其余本轮 CNN 权重、预测、探针分数与明细都一并保存。无可供推理的外部测试集承诺。

## 文件含义

* protocol.md 区分先前结果与后续探索。脚本入口依序列出。common.py 的 R 指前包 runs，M 仅写本包 new_models。归档数据不含 h0。S3a/S6a 为本次静态折外树输出适配，不能标成旧 SFixed3/6 主表。
* new_models 含新增四臂 96 套权重、自然窗 logits 与训练损失。control_training.csv 是三臂训练检查，P3 只比对原终点，不重复存。S_training.csv 与 teacher_reversal.csv 核对分组约束和三、六轴原始折外教师。阶段内以同一源人员拆出三个教师子折。分组按子折×动作在 32 维加速度统计上作递归主轴划分，保持组大小。S 以存档 P 的中心配平真类以外的质量，先做 log odds 平移再用加权比例拟合。教师在原窗评分，学生用增强窗。这一设计固定本轮比较的增强与目标归属，和旧版动态教师重算有别。
* predictions 每个 npz 对应库、外层源折、种子、方法。行号依照前包每折设计的 eval_idx 和本包各库的 *_arrow.csv.gz 中同折的 row 顺序。z 为正反×窗口×类别。P3 文件中 ft、it 另有首维重复号，dense 为密集有效中心，rev5 为五通道全倒。geometry 的最后一维依次为相对训练下楼 95% 阈值的距离、正交补同量、余弦相似度、余弦最近中心是否下楼。sur_geo 首维依次是 ft0、it0、ft1、it1。WISDM 的下楼均指合并楼梯。surrogate_* 记录时域与频域误差，评估在转换成 float32 用于推断前完成。
* direction 表只追踪某个真实动作是否被判成下楼或合并楼梯。flow 是全目的地，phase 是相位、起点固定的倒放与卷积结构对照，geometry 与 joint 是中心近似程度。pairs 是原 CNN 的二类和多类指标，even/odd 为正反 logits 的半和/半差。natural 是原首选类别的 F1 与准确率。link 的 rival_r 是同人同动作平走正向分数和目标分差的 Spearman 相关，adjusted_r 以幅度、差分能量、两个频带占比的秩作线性残差化。真下楼取平走减下楼，其他动作取下楼减本类。此处不把相关解释成中介。
* walk_arrow 和 walk_pairs 来自仅用平走训练的方向判别。*_arrow.csv.gz 的 odd0 至 odd11 按 1、2、4、8 采样点依次是模长三次增量、中心差分模长三次增量、反对称互相关。probe 为使用成对动作真标签训练的另一个实验。AD 为旧加速度+差分，AG 为加速度+角速度，O 为时间不对称量，ADO 和 AGO 为两侧同加 O。add_G 是 ADO_G 减 ADO，original 是 AG 减 AD，plus_odd 是 AGO 减 ADO，interaction 为后者与原差的差。设备等权版本 device_equal，排除设备及正则化敏感性 aicos。后者与主版本不同，人内先平均设备。probe_predictions 与 aicos_predictions 表示第二类概率。
* separation 为 P3、CE、P6 对倒放来源的辨别。space 列的 null 是本报告的正交补，在 pandas 中读取该列时请设 keep_default_na=False。extra 是 P3 扩展，包括真实任务与同维随机子空间、打乱标签各 12 次的控制，改用 orthogonal 字段。错标对照以 extra 为准，separation 只留一次错标。extra_all 含全部重抽和设备无关的种子记录。numerical_order_precheck 为整理训练样本顺序前的数值敏感性快照。separation_predictions 下的来源分数先放倒放平走，随后放真实下楼。natural_ 文件按前缀标明种子、两动作和是否倒放，附 y/p/pred 为来源或动作标签、人员和原模型判决。readout 对比多类重拟合头 H、HO、Habs。指标 all_pair 与 binary 都只对这两种真实动作平均召回，前者允许所有类别竞争，后者仅比对应两分数。lost = binary − all_pair。
* 各 *_detail 均尽量保存到人×种子层，*_person 先合并种子，其余同名主表按人汇总。n 为该指标可计算的人数，positive/negative 是该量相对于 0 的符号数，只在差值表有优劣含义。全类预测均沿原库标签顺序，见前包 prepare.LABELS。AUC 按人计算，100 为完美排序。checks.csv 为从保存的预测另算核对结果。校验程序读取历史运行目录，因此单独查看 CSV 不用执行。
