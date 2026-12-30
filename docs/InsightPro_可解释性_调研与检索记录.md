# InsightPro 可解释性调研与原始数据索引

检索日期 2026-12-30，InsightPro 插件 v0.9.0。这里把「可解释性」拆成通用方法、人因评估和专门应用，共纳入 13 个直接相关领域。通过语义查询定位主题，再用领域目录核对正式 ID。领域发现的原始响应见 [discovery.json](InsightPro_interpretability/discovery.json)。

## 主要洞见与难题

- **事后归因**回答哪些输入对预测分数有贡献。SHAP 的解释对象随缺失特征定义、背景分布和特征依赖的处理而变；按热图遮挡来验证时，还要检查遮挡是否制造了分布外输入。参见 `post-hoc-attribution-I0003`、`P0002`。
- **机制可解释性**回答内部组件如何共同产生行为。路径归因、反事实消融可以检验因果贡献；激活强度、注意力模式或稀疏特征的语义可读性各自只提供部分证据，组件冗余与高阶交互会影响归因。多模态场景还要分开检查视觉、语言和融合路径。参见 `mechanistic-interpretability-I0037`、`P0003`、`multimodal-interpretability-I0014`。
- **概念、原型与内生可解释模型**把解释单位设成可检查的概念、例子、加性分量或规则。原型需要检验跨样本是否仍指向同一部件；概念瓶颈需要检查预测是否经由概念层以及概念是否足以预测；加性模型还要考虑遗漏的交互。参见 `concept-prototype-interpretability-I0017`、`P0033`、`inherently-interpretable-models-and-policies-I0080`。
- **反事实与形式化解释**关注改变什么能翻转预测，以及什么特征集合足以保证预测。反事实应区分预测翻转、数据可行性和现实可行动性；形式化方法能在模型编码和假设下提供充分性与最小性保证，子集最小与全局最短是两种目标。参见 `counterfactual-recourse-P0008`、`formal-explanations-I0003`。
- **自解释理由**要求理由实际承担预测证据。选择证据再预测的模型需要同时检查充分性、覆盖和选择稳定性；短而流畅的理由可以来自标签捷径。参见 `faithful-rationalization-I0001`、`P0010`。
- **训练数据归因**追溯训练样本或数据组对预测的贡献。梯度轨迹、影响函数和基于重训的删除效应各自定义了不同目标，验证时应选与方法目标一致的对照。参见 `data-attribution-I0013`、`I0027`。
- **以人为中心的解释**关心解释是否帮助用户做出更好的决定。应分别测采纳正确建议、拒绝错误建议，以及最终团队表现。推荐、规划和医学影像提供了不同场景的例证，例如计划解释依赖用户认知模型，医学影像的可读证据还需要忠实性验证。参见 `human-ai-decision-reliance-I0135`、`explainable-rec-I0048`、`explainable-planning-I0004`、`interpretable-medical-diagnosis-I0003`。

如果用于可穿戴 HAR，可以先读事后归因、机制干预和概念原型三个领域。可分别检验输入通道或时间段的贡献、替换同一活动片段后模型是否响应、以及步态周期等可检查概念是否足以支持预测。跨人验证时应记录同类活动在不同受试者上的解释稳定性。这里的 HAR 设计是根据库内方法推导的应用方向。

## 全量导出

每个领域的目录包含 `full_domain_context.jsonl`（完整洞见与难题列表）、`entry_details.jsonl`（逐条详情，保留 API 给出的成员证据和适用条件）、`papers.jsonl`（论文书目列表）、`paper_cards.jsonl`（论文原始卡片字段）和 `full_domain_manifest.json`（领域统计与分页信息）。JSONL 每行一条记录，可按 ID 分批读取。原始字段以英文保存。

不同领域可以关联同一论文。论文卡片是公开 API 提供的记录，原文需要沿书目来源访问。以下调研覆盖划定的 13 个库内领域，文献范围受 InsightPro 收录限制。



| InsightPro 领域 ID | 洞见 | 难题 | 论文 | 条目详情 | 论文卡片 |
|---|---:|---:|---:|---|---|
| `concept-prototype-interpretability` | 91 | 66 | 338 | [JSONL](InsightPro_interpretability/concept-prototype-interpretability/entry_details.jsonl) | [JSONL](InsightPro_interpretability/concept-prototype-interpretability/paper_cards.jsonl) |
| `counterfactual-recourse` | 42 | 44 | 211 | [JSONL](InsightPro_interpretability/counterfactual-recourse/entry_details.jsonl) | [JSONL](InsightPro_interpretability/counterfactual-recourse/paper_cards.jsonl) |
| `data-attribution` | 52 | 63 | 183 | [JSONL](InsightPro_interpretability/data-attribution/entry_details.jsonl) | [JSONL](InsightPro_interpretability/data-attribution/paper_cards.jsonl) |
| `explainable-planning` | 8 | 3 | 70 | [JSONL](InsightPro_interpretability/explainable-planning/entry_details.jsonl) | [JSONL](InsightPro_interpretability/explainable-planning/paper_cards.jsonl) |
| `explainable-rec` | 20 | 17 | 112 | [JSONL](InsightPro_interpretability/explainable-rec/entry_details.jsonl) | [JSONL](InsightPro_interpretability/explainable-rec/paper_cards.jsonl) |
| `faithful-rationalization` | 41 | 14 | 170 | [JSONL](InsightPro_interpretability/faithful-rationalization/entry_details.jsonl) | [JSONL](InsightPro_interpretability/faithful-rationalization/paper_cards.jsonl) |
| `formal-explanations` | 17 | 8 | 70 | [JSONL](InsightPro_interpretability/formal-explanations/entry_details.jsonl) | [JSONL](InsightPro_interpretability/formal-explanations/paper_cards.jsonl) |
| `human-ai-decision-reliance` | 108 | 32 | 358 | [JSONL](InsightPro_interpretability/human-ai-decision-reliance/entry_details.jsonl) | [JSONL](InsightPro_interpretability/human-ai-decision-reliance/paper_cards.jsonl) |
| `inherently-interpretable-models-and-policies` | 113 | 119 | 429 | [JSONL](InsightPro_interpretability/inherently-interpretable-models-and-policies/entry_details.jsonl) | [JSONL](InsightPro_interpretability/inherently-interpretable-models-and-policies/paper_cards.jsonl) |
| `interpretable-medical-diagnosis` | 3 | 5 | 46 | [JSONL](InsightPro_interpretability/interpretable-medical-diagnosis/entry_details.jsonl) | [JSONL](InsightPro_interpretability/interpretable-medical-diagnosis/paper_cards.jsonl) |
| `mechanistic-interpretability` | 110 | 77 | 453 | [JSONL](InsightPro_interpretability/mechanistic-interpretability/entry_details.jsonl) | [JSONL](InsightPro_interpretability/mechanistic-interpretability/paper_cards.jsonl) |
| `multimodal-interpretability` | 4 | 5 | 41 | [JSONL](InsightPro_interpretability/multimodal-interpretability/entry_details.jsonl) | [JSONL](InsightPro_interpretability/multimodal-interpretability/paper_cards.jsonl) |
| `post-hoc-attribution` | 126 | 142 | 902 | [JSONL](InsightPro_interpretability/post-hoc-attribution/entry_details.jsonl) | [JSONL](InsightPro_interpretability/post-hoc-attribution/paper_cards.jsonl) |
| **合计** | **735** | **595** | **3383** | | |

已核对 13 个领域的条目与详情 ID、论文列表与卡片 ID 及详情引用关系。共保留 6,707 条成员证据，论文跨领域去重后为 3,383 篇。论文列统计领域内记录，其中 3,380 条标有可用来源卡片，其余保留公开 API 返回的书目记录。逐领域校验结果见 [coverage.json](InsightPro_interpretability/coverage.json)。
