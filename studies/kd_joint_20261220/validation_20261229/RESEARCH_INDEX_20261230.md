# 2026-12-30 研究资料导航与公开同步范围

本页为研究入口，不替代训练协议或任何冻结证据文件。两条研究线并行：数学与蒸馏方法、动作混淆与模型可解释性。目前尚未确立统一优于基线的新算法；源端开发评估不能称独立外部确认。

## 1. 数学方法与蒸馏
- [三轮研究客观综合](REPORT_20261230_三轮研究客观综合.md)；[三库研究框架](THREE_DATASETS.md)。
- [并行推进与配平容量诊断](parallel_20261230/README.md)；[单对手分配](parallel_20261230/algorithm_pilot/README.md)；[严格风险减量](parallel_20261230/risk_suppression_pilot/README.md)。同时保留正负结果、冻结合同、计分代码及独立复核。
- [前期公平比较及匹配 CNN](../journal_20261226/README.md)；[前期独立复核](../local_continuation_20261226/final_20261226/README.md)。

## 2. 可解释性与双路创新
- [步态混淆：数据观察与 InsightPro 六种创新方式](gait_explanation_20261230/README.md)；[传感线索](gait_explanation_20261230/biomechanics_probe/README.md)；[模型时间方向](gait_explanation_20261230/model_probe/README_模型时间证据.md)；[G06 近对检验](gait_explanation_20261230/insight_g06_probe/README.md)。
- [六种思考方式](gait_explanation_20261230/insightpro/INSIGHT_SIX_LENSES.md)；[公共文献记录](gait_explanation_20261230/insightpro/WEB_PRIMARY_NOTES.md)；[两项研究构想](gait_explanation_20261230/insightpro_task/outputs/IDEA.md)。
- [云端复审与独立审计](cloud_review_1f00449d/README.md)；[云端干预与独立审计](cloud_intervention_1f00449d/README.md)。

## 3. 公开仓库与本地完整研究的边界
此次公开同步选择研究代码、协议、汇总统计、对照和自主撰写的文献/构想报告。原始数据集、逐窗预测及配对、逐人明细、模型权重、训练缓存、运行日志、完整原始导出、InsightPro 原始库快照及重复归档不在本次提交内。已有研究目录及完整本地校验清单未删除或重写。各实验原 README 所列本地依赖及原包清单可能不在公开仓库；不能把当前精简仓库视为可直接完成全部数值复算的自包含发布包。原始数据需要依据各数据集的获取与使用许可单独准备。

历史会议与本科实验文档移至 [历史目录](../../../docs/历史/)，旧 PDF 及其他历史研究不在这次清理范围；本次不删除远端历史 PDF。
