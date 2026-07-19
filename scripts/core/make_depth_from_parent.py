from __future__ import annotations

"""Generate candidate encoder/decoder skill edits for one beam-search depth.

This is the default candidate generation script used by run_depth.py. Candidate
edits are represented as structured operations and may use add / replace /
delete, so the search can modify rules in place instead of only appending text.
"""

import argparse
import json
import re
from pathlib import Path

from common import call_llm


DEFAULT_EXP = Path(__file__).resolve().parents[1]


ENCODER_TASK_PROPOSITIONS_OLD = "3. 整理命题：用短句列出本章新增或强化的事实，句式类似："
ENCODER_ACTION_CONSTRAINT_OLD = "- 若不确定是创建还是更新，优先使用 update。"
DECODER_PLAN_OLD = "1. 先生成“本章计划”。"
DECODER_EXPAND_OLD = "2. 再把“本章计划”扩充成完整小说正文。"
DECODER_LENGTH_OLD = "默认生成 1200-2000 字。若本章剧情很短，至少生成 800 字。"


ENCODER_CANDIDATES = [
    {
        "name": "m_fact_chain_replace",
        "dimension": "M",
        "type": "exploit",
        "op": "replace",
        "summary": "m-fact-chain-replace",
        "old_text": "1. 整理剧情：200 字以内，仅包含本章发生的故事线，不评价、不扩写。",
        "new_text": "1. 整理剧情：200 字以内，按原文顺序写清本章主线；尽量覆盖关键人物、地点、动作和结果，不评价、不扩写。",
        "rationale": "把事实链要求放到摘要原规则位置，而不是末尾追加。",
    },
    {
        "name": "m_state_delta_add",
        "dimension": "M",
        "type": "explore",
        "op": "add",
        "summary": "m-state-delta-add",
        "addendum": "优先抽取相对上一状态发生变化的事实，所有 actions 都要体现状态差分；不要把静态背景误写成本章变化。",
        "rationale": "轻量探索状态差分，不替换原规则。",
    },
    {
        "name": "m_minimal_evidence_delete",
        "dimension": "M",
        "type": "contrast",
        "op": "delete",
        "summary": "m-minimal-evidence-delete",
        "old_text": "只保留还原本章必需的最小证据，减少噪声和泛化描述。",
        "rationale": "测试删除过度最小化约束，避免关键实体被压掉。",
    },
    {
        "name": "i_entity_action_result_replace",
        "dimension": "I",
        "type": "exploit",
        "op": "replace",
        "summary": "i-entity-action-result-replace",
        "old_text": ENCODER_TASK_PROPOSITIONS_OLD,
        "new_text": "3. 整理命题：用实体-动作-结果格式列出本章新增或强化的确定事实，句式类似：",
        "rationale": "历史有效方向应替换命题规则本身，而不是末尾补丁。",
    },
    {
        "name": "i_cause_action_result_add",
        "dimension": "I",
        "type": "explore",
        "op": "add",
        "summary": "i-cause-action-result-add",
        "addendum": "若原文明确给出触发原因，请在 proposition/action 中保留原因-行动-直接结果；若原因未明，明确不要补因果。",
        "rationale": "探索因果链，但保留无证据因果边界。",
    },
    {
        "name": "i_missing_entity_replace",
        "dimension": "I",
        "type": "contrast",
        "op": "replace",
        "summary": "i-missing-entity-replace",
        "old_text": "2. 定义本章功能：可多选，例如：",
        "new_text": "2. 定义本章功能并检查关键实体覆盖：列出本章功能时，必须让关键人物、地点、物件、势力至少出现在 chapter_functions、propositions 或 actions 之一中。例如：",
        "rationale": "把 missing_entity 嵌入功能定义处，减少关键实体漏抽。",
    },
    {
        "name": "c_no_relation_drift_add",
        "dimension": "C",
        "type": "exploit",
        "op": "add",
        "summary": "c-no-relation-drift-add",
        "addendum": "别名、身份、势力归属不得拆成新实体；不确定关系必须标注为不确定，不能进入 actions。",
        "rationale": "关系漂移约束较安全，适合 add。",
    },
    {
        "name": "c_fact_boundary_replace",
        "dimension": "C",
        "type": "explore",
        "op": "replace",
        "summary": "c-fact-boundary-replace",
        "old_text": ENCODER_ACTION_CONSTRAINT_OLD,
        "new_text": "- 若不确定是创建还是更新，优先使用 update；但 actions 只能写确定事实和明确状态变化，推测、传闻、背景约束不得进入 actions。",
        "rationale": "把事实边界放到 action 约束位置，直接影响状态更新。",
    },
    {
        "name": "c_no_unsupported_cause_replace",
        "dimension": "C",
        "type": "contrast",
        "op": "replace",
        "summary": "c-no-unsupported-cause-replace",
        "old_text": "- 不要凭空创造章节中没有出现的重要事实。",
        "new_text": "- 不要凭空创造章节中没有出现的重要事实；不要抽取原文没有支持的动机、因果或幕后关系。",
        "rationale": "用 replace 强化已有事实约束。",
    },
    {
        "name": "r_prop_action_alignment_add",
        "dimension": "R",
        "type": "exploit",
        "op": "add",
        "summary": "r-prop-action-alignment-add",
        "addendum": "每条关键 proposition 尽量能在 actions 中找到对应状态更新；若只适合作为背景约束，明确不要写入 actions。",
        "rationale": "对齐规则不会破坏原结构，适合 add。",
    },
    {
        "name": "r_action_order_replace",
        "dimension": "R",
        "type": "explore",
        "op": "replace",
        "summary": "r-action-order-replace",
        "old_text": "4. 生成 Action，用于创建或更新世界观、势力、人物信息。",
        "new_text": "4. 生成 Action，用于创建或更新世界观、势力、人物信息；actions 必须尽量按原文章节发生顺序排列，便于 decoder 顺序落地。",
        "rationale": "把顺序要求放到 action 生成规则本身。",
    },
    {
        "name": "r_result_index_replace",
        "dimension": "R",
        "type": "contrast",
        "op": "replace",
        "summary": "r-result-index-replace",
        "old_text": "\"content\": \"徐凤年被外界视为纨绔世子，但其身份与北凉王府密切相关。\"",
        "new_text": "\"content\": \"徐凤年被外界视为纨绔世子，但其身份与北凉王府密切相关；本条末尾写清本章造成的结果或章节功能。\"",
        "rationale": "通过示例约束 action content 写清结果。",
    },
]


DECODER_CANDIDATES = [
    {
        "name": "m_fact_restorer_replace",
        "dimension": "M",
        "type": "exploit",
        "op": "replace",
        "summary": "m-fact-restorer-replace",
        "old_text": DECODER_PLAN_OLD,
        "new_text": "1. 先生成“事实还原计划”：按本章剧情、命题和 actions 梳理 3-5 个连续段落目标，先覆盖核心事实，再补风格。",
        "rationale": "把 fact_restorer 写到计划步骤本身。",
    },
    {
        "name": "m_continuity_editor_add",
        "dimension": "M",
        "type": "explore",
        "op": "add",
        "summary": "m-continuity-editor-add",
        "addendum": "优先保持上一章和状态库中的人物、势力、地点连续；补写过渡时不能制造身份、位置或关系跳变。",
        "rationale": "连续性是补充检查，适合 add。",
    },
    {
        "name": "m_minimal_scene_delete",
        "dimension": "M",
        "type": "contrast",
        "op": "delete",
        "summary": "m-minimal-scene-delete",
        "old_text": "若本章剧情很短，至少生成 800 字。",
        "rationale": "测试删除最低字数约束，避免为了凑字扩写无关内容。",
    },
    {
        "name": "i_entity_action_landing_replace",
        "dimension": "I",
        "type": "exploit",
        "op": "replace",
        "summary": "i-entity-action-landing-replace",
        "old_text": "- 每个段落目标需要对应本章目的、关键命题或新增信息。",
        "new_text": "- 每个段落目标需要对应本章目的、关键命题或新增信息，并标出关键实体、动作和结果分别落在哪一段。",
        "rationale": "历史有效方向应替换段落目标规则。",
    },
    {
        "name": "i_causal_landing_add",
        "dimension": "I",
        "type": "explore",
        "op": "add",
        "summary": "i-causal-landing-add",
        "addendum": "若输入明确包含触发原因，请把触发原因、人物行动、直接结果写成连续叙事推进；若原因不明确，不要补动机。",
        "rationale": "探索因果落地，但不覆盖原流程。",
    },
    {
        "name": "i_missing_check_replace",
        "dimension": "I",
        "type": "contrast",
        "op": "replace",
        "summary": "i-missing-check-replace",
        "old_text": "- 实体连续性：上一章和状态库中的关键人物、势力、地点是否保持身份与关系一致。",
        "new_text": "- 实体连续性与缺失检查：上一章、状态库和本章新增信息中的关键人物、势力、地点、物件是否保持身份与关系一致，且是否全部自然出现在正文中。",
        "rationale": "把 missing_check 写到自检规则中。",
    },
    {
        "name": "c_no_relation_drift_replace",
        "dimension": "C",
        "type": "exploit",
        "op": "replace",
        "summary": "c-no-relation-drift-replace",
        "old_text": "2. 不要违背当前世界观、势力和人物信息。",
        "new_text": "2. 不要违背当前世界观、势力和人物信息；补写细节不能改变人物关系、势力关系、事件结果或已确认状态。",
        "rationale": "关系漂移约束应替换总要求。",
    },
    {
        "name": "c_no_unsupported_cause_replace",
        "dimension": "C",
        "type": "explore",
        "op": "replace",
        "summary": "c-no-unsupported-cause-replace",
        "old_text": "- 允许适度补写细节，但补写内容不能改变命题、人物关系、时间线或世界设定。",
        "new_text": "- 允许适度补写细节，但补写内容不能改变命题、人物关系、时间线或世界设定；不要把没有证据的动机、因果、幕后关系写成事实。",
        "rationale": "将 unsupported cause 约束放入补写规则。",
    },
    {
        "name": "c_boundary_guard_replace",
        "dimension": "C",
        "type": "contrast",
        "op": "replace",
        "summary": "c-boundary-guard-replace",
        "old_text": "- 区分必须写入正文的核心事实和只作为边界约束的背景状态。",
        "new_text": "- 区分必须写入正文的核心事实和只作为边界约束的背景状态；背景约束只用于避免冲突，不写成新剧情事实。",
        "rationale": "把 boundary_guard 写入计划规则。",
    },
    {
        "name": "r_prop_to_scene_replace",
        "dimension": "R",
        "type": "exploit",
        "op": "replace",
        "summary": "r-prop-to-scene-replace",
        "old_text": "- 不要逐条复述命题，而是通过人物行动、对话、场景反应和叙事推进体现事实。",
        "new_text": "- 不要逐条复述命题，而是把关键命题转成场景动作、对话反应或结果句，通过叙事推进体现事实。",
        "rationale": "命题转场景应替换原表达规则。",
    },
    {
        "name": "r_result_first_add",
        "dimension": "R",
        "type": "explore",
        "op": "add",
        "summary": "r-result-first-add",
        "addendum": "每个主要段落末尾尽量体现事件结果或状态变化，避免只写动作而没有结果。",
        "rationale": "结果句是补充约束，适合 add。",
    },
    {
        "name": "r_action_order_replace",
        "dimension": "R",
        "type": "contrast",
        "op": "replace",
        "summary": "r-action-order-replace",
        "old_text": DECODER_EXPAND_OLD,
        "new_text": "2. 再按 actions 和本章剧情的顺序把“本章计划”扩充成完整小说正文，避免时间线重排。",
        "rationale": "把 action_order 写到扩写步骤本身。",
    },
]


ENCODER_COVERAGE_REPAIR_CANDIDATES = [
    {
        "name": "m_required_event_spine_replace",
        "dimension": "M",
        "type": "exploit",
        "op": "replace",
        "summary": "m-required-event-spine-replace",
        "old_text": "1. 整理剧情：200 字以内，仅包含本章发生的故事线，不评价、不扩写。",
        "new_text": "1. 整理剧情：200 字以内，按原文顺序写成本章不可遗漏事件骨架；必须覆盖关键人物、地点、动作、冲突和结果，不评价、不扩写。",
        "rationale": "把 d21 的局部因果补丁升级为 summary 内的章节级事件骨架，避免长章漏覆盖。",
    },
    {
        "name": "m_core_events_in_functions_replace",
        "dimension": "M",
        "type": "explore",
        "op": "replace",
        "summary": "m-core-events-in-functions-replace",
        "old_text": "2. 定义本章功能：可多选，例如：",
        "new_text": "2. 定义本章功能和不可遗漏对象：可多选；若某人物、地点、物件、势力或事件缺失会导致章节失真，必须写入本章功能或命题。例如：",
        "rationale": "把覆盖检查放入 decoder 能看到的 chapter_functions。",
    },
    {
        "name": "m_no_background_overwrite_add",
        "dimension": "M",
        "type": "contrast",
        "op": "add",
        "summary": "m-no-background-overwrite-add",
        "addendum": "整理剧情时，本章实际发生事件优先于背景解释；背景只能补充边界，不能替代本章事件骨架。",
        "rationale": "防止边界约束压掉本章实际事件。",
    },
    {
        "name": "i_cause_action_result_replace",
        "dimension": "I",
        "type": "exploit",
        "op": "replace",
        "summary": "i-cause-action-result-replace",
        "old_text": ENCODER_TASK_PROPOSITIONS_OLD,
        "new_text": "3. 整理命题：按原文顺序列出本章不可遗漏事实，优先写成原因-行动-直接结果；原因未明时写人物-动作-结果，不补无证据动机，句式类似：",
        "rationale": "把 d21 的 add 因果规则改成 replace，直接控制 propositions。",
    },
    {
        "name": "i_entity_scene_result_replace",
        "dimension": "I",
        "type": "explore",
        "op": "replace",
        "summary": "i-entity-scene-result-replace",
        "old_text": "3. 整理命题：用短句列出本章新增或强化的事实，句式类似：",
        "new_text": "3. 整理命题：每条关键命题尽量包含人物/地点/动作/结果四要素；若缺少地点或结果会影响还原，必须补入，句式类似：",
        "rationale": "提升 Entity Recall 和 SummaC，避免只抽抽象因果。",
    },
    {
        "name": "i_missing_core_entity_replace",
        "dimension": "I",
        "type": "contrast",
        "op": "replace",
        "summary": "i-missing-core-entity-replace",
        "old_text": "2. 定义本章功能：可多选，例如：",
        "new_text": "2. 定义本章功能并检查关键实体覆盖：人物、地点、物件、势力、事件结果只要支撑本章主线，必须至少出现在 chapter_functions、propositions 或 actions 之一。例如：",
        "rationale": "针对 d21 输掉的实体召回做硬约束。",
    },
    {
        "name": "c_fact_boundary_replace",
        "dimension": "C",
        "type": "exploit",
        "op": "replace",
        "summary": "c-fact-boundary-replace",
        "old_text": ENCODER_ACTION_CONSTRAINT_OLD,
        "new_text": "- 若不确定是创建还是更新，优先使用 update；actions 只能写本章确定发生的事实、明确状态变化和不可遗漏结果，推测、传闻、背景解释不得进入 actions。",
        "rationale": "继承 depth8 成功方向，同时强调不可遗漏结果。",
    },
    {
        "name": "c_no_unsupported_cause_replace",
        "dimension": "C",
        "type": "explore",
        "op": "replace",
        "summary": "c-no-unsupported-cause-replace",
        "old_text": "- 不要凭空创造章节中没有出现的重要事实。",
        "new_text": "- 不要凭空创造章节中没有出现的重要事实；不要抽取原文没有支持的动机、因果或幕后关系；不要用背景猜测替代本章事件。",
        "rationale": "修复长程时容易被背景带偏的问题。",
    },
    {
        "name": "c_delete_minimal_evidence_guard",
        "dimension": "C",
        "type": "contrast",
        "op": "delete",
        "summary": "c-delete-minimal-evidence-guard",
        "old_text": "只保留还原本章必需的最小证据，减少噪声和泛化描述。",
        "rationale": "若父节点含过度最小化规则则删除；没有则自动过滤。",
    },
    {
        "name": "r_action_order_replace",
        "dimension": "R",
        "type": "exploit",
        "op": "replace",
        "summary": "r-action-order-replace",
        "old_text": "4. 生成 Action，用于创建或更新世界观、势力、人物信息。",
        "new_text": "4. 生成 Action，用于创建或更新世界观、势力、人物信息；actions 必须按本章事件发生顺序排列，并优先记录会改变人物、关系、地点或剧情结果的事件。",
        "rationale": "让 decoder 按动作顺序落地事件骨架。",
    },
    {
        "name": "r_prop_action_coverage_add",
        "dimension": "R",
        "type": "explore",
        "op": "add",
        "summary": "r-prop-action-coverage-add",
        "addendum": "每条不可遗漏 proposition 必须能在 summary 或 actions 中找到对应落点；若不能写入 actions，需在 proposition 中保留足够具体的人物、动作和结果。",
        "rationale": "修复 propositions 和 actions 脱节造成的正文漏写。",
    },
    {
        "name": "r_result_index_replace",
        "dimension": "R",
        "type": "contrast",
        "op": "replace",
        "summary": "r-result-index-replace",
        "old_text": "\"content\": \"徐凤年被外界视为纨绔世子，但其身份与北凉王府密切相关。\"",
        "new_text": "\"content\": \"徐凤年被外界视为纨绔世子，但其身份与北凉王府密切相关；本条末尾写清本章造成的结果或章节功能。\"",
        "rationale": "保留结果导向，但只作用于示例，避免过强。",
    },
]


DECODER_COVERAGE_REPAIR_CANDIDATES = [
    {
        "name": "m_coverage_plan_replace",
        "dimension": "M",
        "type": "exploit",
        "op": "replace",
        "summary": "m-coverage-plan-replace",
        "old_text": DECODER_PLAN_OLD,
        "new_text": "1. 先生成“事实覆盖计划”：从本章剧情、命题和 Actions 中列出不可遗漏事件骨架，并为每个事件安排正文落点。",
        "rationale": "把生成前计划从自由规划改成覆盖计划。",
    },
    {
        "name": "m_core_before_style_replace",
        "dimension": "M",
        "type": "explore",
        "op": "replace",
        "summary": "m-core-before-style-replace",
        "old_text": "- 先覆盖核心事件，再补足氛围、心理和过渡。",
        "new_text": "- 必须先逐项覆盖本章剧情、关键命题和 Actions 中的核心事件，再补足氛围、心理和过渡；不得用氛围描写替代事件。",
        "rationale": "直接修复 SummaC/实体覆盖不足。",
    },
    {
        "name": "m_delete_min_length",
        "dimension": "M",
        "type": "contrast",
        "op": "delete",
        "summary": "m-delete-min-length",
        "old_text": "若本章剧情很短，至少生成 800 字。",
        "rationale": "减少为凑字带来的扩写和偏移。",
    },
    {
        "name": "i_entity_action_landing_replace",
        "dimension": "I",
        "type": "exploit",
        "op": "replace",
        "summary": "i-entity-action-landing-replace",
        "old_text": "- 每个段落目标需要对应本章目的、关键命题或新增信息。",
        "new_text": "- 每个段落目标需要对应本章目的、关键命题或新增信息，并标出关键人物、地点、动作和结果分别落在哪一段；没有落点的核心事实必须补入计划。",
        "rationale": "让 decoder 显式落地关键实体和结果。",
    },
    {
        "name": "i_missing_check_replace",
        "dimension": "I",
        "type": "explore",
        "op": "replace",
        "summary": "i-missing-check-replace",
        "old_text": "- 实体连续性：上一章和状态库中的关键人物、势力、地点是否保持身份与关系一致。",
        "new_text": "- 实体连续性与覆盖检查：上一章、状态库、本章剧情、命题和 Actions 中的关键人物、势力、地点、物件是否保持一致，且是否全部自然出现在正文中。",
        "rationale": "专门补 depth21 输掉的 Entity Recall。",
    },
    {
        "name": "i_no_entity_swap_add",
        "dimension": "I",
        "type": "contrast",
        "op": "add",
        "summary": "i-no-entity-swap-add",
        "addendum": "若多个角色同场出现，必须保留各自动作和关系，不得把 A 的动作、情绪或结果转移给 B。",
        "rationale": "减少长章中人物关系错位。",
    },
    {
        "name": "c_boundary_guard_replace",
        "dimension": "C",
        "type": "exploit",
        "op": "replace",
        "summary": "c-boundary-guard-replace",
        "old_text": "- 区分必须写入正文的核心事实和只作为边界约束的背景状态。",
        "new_text": "- 区分必须写入正文的核心事实和只作为边界约束的背景状态；核心事实必须落地，背景约束只用于避免冲突，不写成新剧情事实。",
        "rationale": "保留 d21 top1 的 boundary guard，并补上核心事实必须落地。",
    },
    {
        "name": "c_no_unsupported_cause_replace",
        "dimension": "C",
        "type": "explore",
        "op": "replace",
        "summary": "c-no-unsupported-cause-replace",
        "old_text": "- 允许适度补写细节，但补写内容不能改变命题、人物关系、时间线或世界设定。",
        "new_text": "- 允许适度补写细节，但补写内容不能改变命题、人物关系、时间线或世界设定；不要把没有证据的动机、因果、幕后关系写成事实。",
        "rationale": "继承早期有效的 unsupported-cause 克制。",
    },
    {
        "name": "c_no_background_as_plot_add",
        "dimension": "C",
        "type": "contrast",
        "op": "add",
        "summary": "c-no-background-as-plot-add",
        "addendum": "状态库和上一章正文只提供边界与连续性，不能替代本章剧情；正文主线必须来自本章剧情、命题和 Actions。",
        "rationale": "避免长程生成被状态库带偏。",
    },
    {
        "name": "r_action_order_replace",
        "dimension": "R",
        "type": "exploit",
        "op": "replace",
        "summary": "r-action-order-replace",
        "old_text": DECODER_EXPAND_OLD,
        "new_text": "2. 再按本章剧情、命题和 Actions 的顺序把“事实覆盖计划”扩充成完整小说正文，避免时间线重排或跳过事件。",
        "rationale": "把顺序和覆盖绑定到扩写步骤。",
    },
    {
        "name": "r_prop_to_scene_replace",
        "dimension": "R",
        "type": "explore",
        "op": "replace",
        "summary": "r-prop-to-scene-replace",
        "old_text": "- 不要逐条复述命题，而是通过人物行动、对话、场景反应和叙事推进体现事实。",
        "new_text": "- 不要逐条复述命题，而是把每条关键命题转成可见的人物行动、对话反应、场景变化或结果句；不能只写抽象概括。",
        "rationale": "提高 SummaC-style 覆盖，不让命题消失。",
    },
    {
        "name": "r_result_closure_add",
        "dimension": "R",
        "type": "contrast",
        "op": "add",
        "summary": "r-result-closure-add",
        "addendum": "每个主要事件写完后必须给出直接结果或状态变化；若结果不明，只写原文可支持的变化，不补猜测。",
        "rationale": "补结果覆盖，同时保持因果克制。",
    },
]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def apply_candidate(base: str, depth: int, item: dict) -> tuple[str | None, str]:
    op = item["op"]
    if op == "add":
        addendum = item["addendum"]
        label = item["summary"]
        return base.rstrip() + f"\n\n## Joint Beam Search Depth {depth:02d} Candidate Edit\n\n{label}\n\n{addendum}\n", "ok:add"

    old_text = item.get("old_text", "")
    count = base.count(old_text)
    if count != 1:
        return None, f"fail:{op}:old_text_count={count}"

    if op == "replace":
        new_text = item["new_text"]
        return base.replace(old_text, new_text), "ok:replace"
    if op == "delete":
        return base.replace(old_text, ""), "ok:delete"
    return None, f"fail:unknown_op={op}"


def candidate_items(depth: int, prefix: str, specs: list[dict]) -> list[dict]:
    rows = []
    for idx, spec in enumerate(specs, 1):
        item = {
            "id": f"d{depth:02d}_{prefix}_{idx:02d}_{spec['name']}",
            "dimension": spec["dimension"],
            "type": spec["type"],
            "op": spec["op"],
            "summary": spec["summary"],
            "rationale": spec["rationale"],
        }
        if spec["op"] == "add":
            item["addendum"] = spec["addendum"]
        else:
            item["old_text"] = spec["old_text"]
            if spec["op"] == "replace":
                item["new_text"] = spec["new_text"]
        rows.append(item)
    return rows


def read_feedback(path: Path | None, max_chars: int = 12000) -> str:
    if path is None or not path.exists():
        return "Null"
    text = read(path).strip()
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def parse_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise
        obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError("LLM coarse screen must return a JSON object.")
    return obj


def llm_screen_pairs(pairs: list[dict], enc_items: list[dict], dec_items: list[dict], feedback: str, keep: int) -> list[dict]:
    keep = min(keep, len(pairs))
    enc_meta = {
        item["id"]: {
            "id": item["id"],
            "dimension": item["dimension"],
            "type": item["type"],
            "op": item["op"],
            "summary": item["summary"],
            "rationale": item["rationale"],
            "patch_status": item.get("patch_status", ""),
        }
        for item in enc_items
        if item.get("patch_status", "").startswith("ok:")
    }
    dec_meta = {
        item["id"]: {
            "id": item["id"],
            "dimension": item["dimension"],
            "type": item["type"],
            "op": item["op"],
            "summary": item["summary"],
            "rationale": item["rationale"],
            "patch_status": item.get("patch_status", ""),
        }
        for item in dec_items
        if item.get("patch_status", "").startswith("ok:")
    }
    pair_briefs = [
        {
            "pair_id": pair["pair_id"],
            "encoder": enc_meta[pair["encoder_candidate_id"]],
            "decoder": dec_meta[pair["decoder_candidate_id"]],
        }
        for pair in pairs
    ]
    system = (
        "你是小说长文本一致性实验的 beam search 粗筛评审。"
        "你的任务是从 encoder/decoder 候选组合中选择最值得真实生成和评测的 pair。"
        "只依据给定候选元信息和历史反馈判断，不要编造实验分数。"
    )
    user = f"""本轮共有 {len(pairs)} 个 encoder/decoder pair，需要粗筛出 top {keep} 进入真实生成和评测。

实验目标：提高小说章节还原的一致性，重点减少无证据扩写、人物/关系漂移、因果错配、关键实体遗漏和章节边界错误。

MICR 维度：
- M：宏观剧情、章节功能、信息组织
- I：实体、动作、结果、关键事实
- C：约束、一致性边界、禁止无证据扩写
- R：结果落地、顺序、状态更新、章节推进

候选类型：
- exploit：沿历史有效方向强化
- explore：探索新方向
- contrast：反向约束或对照

历史反馈 screening_policy：
```text
{feedback}
```

候选 pair：
```json
{json.dumps(pair_briefs, ensure_ascii=False, indent=2)}
```

请为每个入选 pair 给出 1-10 分，并选择 top {keep}。
评分时优先考虑：
1. encoder 产出的结构能否被 decoder 直接消费；
2. 是否继承历史有效方向；
3. 是否能修复长程一致性问题，而不是只提高短程局部分数；
4. 是否避免无证据因果、关系漂移、关键实体遗漏和边界外扩写；
5. encoder/decoder 是否互补，而不是重复或互相冲突。

严格只返回合法 JSON：
{{
  "ranked_pairs": [
    {{"pair_id": "dXX_p001", "score": 9, "reason": "简短原因"}}
  ]
}}

要求：
- `ranked_pairs` 必须正好包含 {keep} 个不同 pair。
- `score` 必须是 1-10 的数字。
- 不要输出 Markdown 或解释。
"""
    raw = call_llm(system, user, max_tokens=12000, temperature=0.0)
    obj = parse_json_object(raw)
    rows = obj.get("ranked_pairs")
    if not isinstance(rows, list):
        raise ValueError("LLM coarse screen JSON missing ranked_pairs list.")

    by_id = {pair["pair_id"]: pair for pair in pairs}
    selected: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        pair_id = str(row.get("pair_id", "")).strip()
        if pair_id not in by_id or pair_id in seen:
            continue
        pair = dict(by_id[pair_id])
        score = float(row.get("score", 0))
        if not 1 <= score <= 10:
            raise ValueError(f"Invalid LLM score for {pair_id}: {score}")
        pair["scores"] = {"screen_mode": "llm", "llm_score": score}
        pair["rationale"] = str(row.get("reason", "")).strip()
        selected.append(pair)
        seen.add(pair_id)

    if len(selected) != keep:
        raise ValueError(f"LLM coarse screen returned {len(selected)} valid unique pairs; expected {keep}.")
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=21)
    ap.add_argument("--parent-encoder", required=True)
    ap.add_argument("--parent-decoder", required=True)
    ap.add_argument("--output-exp", default=str(DEFAULT_EXP), help="实验输出目录；默认是当前仓库根目录")
    ap.add_argument("--feedback-file", help="历史筛选反馈文件；会传入 LLM 粗筛提示词")
    ap.add_argument("--keep", type=int, default=48, help="写入 pruned_pairs.jsonl 的候选对数量")
    ap.add_argument("--variant", choices=["default", "coverage_repair"], default="default")
    args = ap.parse_args()

    exp = Path(args.output_exp).resolve()
    round_dir = exp / "rounds" / f"depth_{args.depth:02d}"
    enc_base = read(Path(args.parent_encoder))
    dec_base = read(Path(args.parent_decoder))
    feedback_path = Path(args.feedback_file).resolve() if args.feedback_file else None
    feedback_exists = bool(feedback_path and feedback_path.exists())
    enc_specs = ENCODER_CANDIDATES
    dec_specs = DECODER_CANDIDATES
    if args.variant == "coverage_repair":
        enc_specs = ENCODER_COVERAGE_REPAIR_CANDIDATES
        dec_specs = DECODER_COVERAGE_REPAIR_CANDIDATES
    enc_items = candidate_items(args.depth, "e", enc_specs)
    dec_items = candidate_items(args.depth, "d", dec_specs)

    patch_rows = []
    valid_enc = []
    for item in enc_items:
        text, status = apply_candidate(enc_base, args.depth, item)
        item["patch_status"] = status
        patch_rows.append({"side": "encoder", "id": item["id"], "op": item["op"], "status": status})
        if text is not None:
            valid_enc.append(item)
            write(round_dir / "candidates" / "encoder" / f"{item['id']}.md", text)

    valid_dec = []
    for item in dec_items:
        text, status = apply_candidate(dec_base, args.depth, item)
        item["patch_status"] = status
        patch_rows.append({"side": "decoder", "id": item["id"], "op": item["op"], "status": status})
        if text is not None:
            valid_dec.append(item)
            write(round_dir / "candidates" / "decoder" / f"{item['id']}.md", text)

    with (round_dir / "encoder_candidates.jsonl").open("w", encoding="utf-8") as f:
        for item in enc_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (round_dir / "decoder_candidates.jsonl").open("w", encoding="utf-8") as f:
        for item in dec_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (round_dir / "patch_report.jsonl").open("w", encoding="utf-8") as f:
        for row in patch_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    pairs = []
    idx = 1
    for e in valid_enc:
        for d in valid_dec:
            pair_id = f"d{args.depth:02d}_p{idx:03d}"
            pairs.append(
                {
                    "pair_id": pair_id,
                    "group": f"strict_joint_{pair_id}",
                    "depth": args.depth,
                    "encoder_candidate_id": e["id"],
                    "encoder_dimension": e["dimension"],
                    "encoder_candidate_type": e["type"],
                    "encoder_op": e["op"],
                    "encoder_skill_file": str(round_dir / "candidates" / "encoder" / f"{e['id']}.md"),
                    "decoder_candidate_id": d["id"],
                    "decoder_dimension": d["dimension"],
                    "decoder_candidate_type": d["type"],
                    "decoder_op": d["op"],
                    "decoder_skill_file": str(round_dir / "candidates" / "decoder" / f"{d['id']}.md"),
                    "scores": {},
                    "rationale": "",
                }
            )
            idx += 1
    feedback = read_feedback(feedback_path)
    pruned_pairs = llm_screen_pairs(pairs, enc_items, dec_items, feedback, args.keep)
    with (round_dir / "all_valid_pairs.jsonl").open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    with (round_dir / "pruned_pairs.jsonl").open("w", encoding="utf-8") as f:
        for pair in pruned_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    lines = [
        f"# Depth {args.depth:02d} OP Candidate Validation",
        "",
        f"- encoder candidates: {len(enc_items)} total, {len(valid_enc)} patch-ok",
        f"- decoder candidates: {len(dec_items)} total, {len(valid_dec)} patch-ok",
        f"- valid pair count: {len(pairs)}",
        f"- pruned pair count: {min(args.keep, len(pairs))}",
        f"- variant: `{args.variant}`",
        "",
        "## Patch Report",
        "",
    ]
    for row in patch_rows:
        lines.append(f"- {row['side']} `{row['id']}` op={row['op']} status={row['status']}")
    write(round_dir / "README.md", "\n".join(lines) + "\n")
    rationale_lines = [
        f"# Depth {args.depth:02d} OP Pruning Rationale",
        "",
        f"Generated from promoted parent skills with `op = add / replace / delete`, variant `{args.variant}`.",
        "Pairs are ranked by an LLM coarse screen, then consumed by the full `run_depth.py` staged funnel.",
        f"Feedback file: `{feedback_path}` ({'found' if feedback_exists else 'not found / not provided'}).",
        "",
    ]
    for pair in pruned_pairs:
        rationale_lines.append(
            f"- {pair['pair_id']} `{pair['encoder_candidate_id']}` + `{pair['decoder_candidate_id']}`: "
            f"{pair['rationale']} (LLM score={pair['scores']['llm_score']})"
        )
    write(round_dir / "pruning_rationale.md", "\n".join(rationale_lines) + "\n")
    print(f"created op-validation candidates in {round_dir}")
    print(
        f"encoder ok {len(valid_enc)}/{len(enc_items)}, "
        f"decoder ok {len(valid_dec)}/{len(dec_items)}, "
        f"pairs {len(pairs)}, pruned {min(args.keep, len(pairs))}"
    )


if __name__ == "__main__":
    main()
