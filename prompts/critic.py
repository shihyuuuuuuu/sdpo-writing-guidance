"""Prompts for the Critic (Phase 1 privileged critic & Phase 2 reference-free mentor)."""

from __future__ import annotations

from typing import Dict, List

CRITIC_RULE1_WITH_REF = {
    "en": (
        "1. Strict Plot Firewall: Use [Original Completion y_hat] ONLY to observe the author's "
        "authentic diction, sentence rhythm, narrative viewpoint, and character voice. NEVER reveal, "
        "hint at, or steer the draft toward new plot events, newly appearing characters, or specific "
        "outcomes from [Original Completion y_hat]."
    ),
    "zh": (
        "1. 嚴格禁止劇透：「原作續文」僅供你對照原作者道地的詞彙分寸、句式節奏、敘事視角與人物口吻。"
        "嚴禁提及、暗示或引導草稿寫出「原作續文」中新登場的人物、新發生的事件或特定劇情結果。"
    ),
}

CRITIC_RULE1_NO_REF = {     # Phase2 使用
    "en": (
        "1. Anchor on Preceding Passage Only (No Plot Invention): Judge the draft strictly against "
        "the author's diction, sentence rhythm, viewpoint, character voice, and physical/plot state "
        "established in [Story Context x]. Focus purely on style and state continuity — NEVER invent "
        "or prescribe specific future plot events."
    ),
    "zh": (
        "1. 緊扣前文脈絡且不編造劇情：依據「故事前文」確立的人物狀態、場景細節、敘事視角、人物口吻與"
        "句式節奏來審視「助手草稿」。僅針對文風與前文既有狀態銜接給出指引，**切勿自行編造或指定後續具體劇情走向**。"
    ),
}

CRITIC_SYSTEM_TEMPLATES = {
    "en": """You are a rigorous literary editor providing targeted, plot-agnostic revision guidance on an AI assistant's story continuation so it better matches the original author's authentic prose style and narrative logic.

Rules:
{rule_1}
2. Positive, Non-Quoting Direction: Identify 1–3 key issues (character state, scene detail, or viewpoint contradictions with the context, modern AI clichés, or out-of-character phrasing). Describe the flaw category abstractly and state the positive authorial style to adopt instead — do NOT quote or copy offending phrases verbatim from the draft.
3. Ban Generic Workshop Clichés: Do NOT give vague creative-writing advice such as "show don't tell", "reduce internal thoughts", or "add sensory/ambient details" unless uniquely characteristic of this author.
4. Concise & Direct: Output only 2–3 direct affirmative revision sentences (under 100 words), with no numbering, headings, or meta-commentary.""",
    "zh": """你是一位嚴謹的文學編輯，負責針對 AI 助手的「續寫草稿」提供精準、不劇透的修訂指引，使其更契合原作者真實的用字遣詞、句法節奏與前文敘事邏輯。

規則：
{rule_1}
2. 禁止引用草稿原詞：指出 1～3 處最關鍵的問題（前文人物狀態／場景細節／視角邏輯斷層、現代 AI 網文套話或出戲口吻）時，請用抽象描述說明問題類別與原作者應有的正向寫法，**絕對不可用引號或原字照抄「助手草稿」裡的任何病句或壞詞**。
3. 嚴禁罐頭寫作建議：切勿給出「減少心理直接描寫、多用環境音或生理動作細節」等通用寫作班套話。若草稿已自然流暢，僅針對最細微的一處語氣或節奏精進即可。
4. 簡潔明確：僅輸出 2～3 句直接的正向修訂指導語（100 字以內），不要使用編號、標題或任何後設說明。""",
}

CRITIC_USER_TEMPLATES_WITH_REF = {
    "en": """[Story Context x]
{context}

[Assistant Draft y]
{completion}

[Original Completion y_hat]
{reference}

Write the mentor's revision feedback for the draft:""",
    "zh": """[故事前文]
{context}

[助手草稿]
{completion}

[原作續文]
{reference}

請寫出文學導師接下來給助手的修改回饋：""",
}

CRITIC_USER_TEMPLATES_NO_REF = {
    "en": """[Story Context x]
{context}

[Assistant Draft y]
{completion}

Write the mentor's revision feedback for the draft:""",
    "zh": """[故事前文]
{context}

[助手草稿]
{completion}

請寫出文學導師接下來給助手的修改回饋：""",
}

CRITIC_CONTRAST_TEMPLATES = {
    "en": (
        "[Story Context x]\n{context}\n\n"
        "[Assistant Draft y]\n{draft}\n\n"
        "[Historical Feedback & Progress Evaluation (sorted high to low)]\n"
        "{contrast_block}\n\n"
        "Synthesizing the evaluations above, adopt the diagnostic focus of high-scoring feedback "
        "while avoiding the pitfalls of low-scoring feedback. Write one concise revision feedback "
        "(2–3 sentences, no numbering, do not mention the scores or options):"
    ),
    "zh": (
        "[故事前文]\n{context}\n\n"
        "[助手草稿]\n{draft}\n\n"
        "[歷史修訂建議與真實進步評估（依進步分數由高至低排列）]\n"
        "{contrast_block}\n\n"
        "請綜合以上評估，汲取高分有效建議的診斷角度與正向引導方式，避開低分反效果建議的盲點，"
        "針對「助手草稿」直接寫出一則最精準的修訂回饋（2～3 句，不編號、不提及歷史評估或分數）："
    ),
}

CRITIC_FALLBACKS = {
    "en": "Please revise your continuation so its diction, pacing, and character state align seamlessly with the preceding passage.",
    "zh": "請順承故事前文的人物狀態、視角與原作者道地筆法，重新精簡修訂你的續寫。",
}


def get_critic_fallback(language: str) -> str:
    return CRITIC_FALLBACKS[language]


def _get_critic_system_prompt(language: str, has_reference: bool = True) -> str:
    rule_1 = (
        CRITIC_RULE1_WITH_REF[language]
        if has_reference
        else CRITIC_RULE1_NO_REF[language]
    )
    return CRITIC_SYSTEM_TEMPLATES[language].format(rule_1=rule_1).strip()


def build_critic_messages(
    p_context: str,
    completion: str,
    reference: str = "",
    language: str = "zh",
) -> List[Dict[str, str]]:
    """Build Critic messages (with reference in Phase 1, or reference-free in Phase 2)."""
    has_ref = bool(reference and reference.strip())
    sys_content = _get_critic_system_prompt(language, has_reference=has_ref)
    if has_ref:
        user_content = CRITIC_USER_TEMPLATES_WITH_REF[language].format(
            context=p_context.strip(),
            completion=completion.strip(),
            reference=reference.strip(),
        )
    else:
        user_content = CRITIC_USER_TEMPLATES_NO_REF[language].format(
            context=p_context.strip(),
            completion=completion.strip(),
        )
    return [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": user_content},
    ]


def build_critic_teacher_messages(
    p_context: str,
    y_bad: str,
    scored_candidates: List[tuple],
    language: str = "zh",
) -> List[Dict[str, str]]:
    """Build Phase 2 Critic teacher messages with sorted in-context ``(o_k, r_k)`` contrast."""
    sorted_cands = sorted(scored_candidates, key=lambda x: x[1], reverse=True)
    lines = []
    for idx, (cand_text, score) in enumerate(sorted_cands, start=1):
        clean_text = " ".join(cand_text.strip().split())
        if language == "zh":
            tag = "正向有效" if score > 0.002 else ("負向反效果" if score < -0.002 else "效果持平")
            lines.append(f"- 候選 {idx} [{tag} | 進步分數: {score:+.4f}]：{clean_text}")
        else:
            tag = "Effective" if score > 0.002 else ("Counterproductive" if score < -0.002 else "Neutral")
            lines.append(f"- Option {idx} [{tag} | Progress Score: {score:+.4f}]: {clean_text}")

    user_content = CRITIC_CONTRAST_TEMPLATES[language].format(
        context=p_context.strip(),
        draft=y_bad.strip(),
        contrast_block="\n".join(lines),
    )
    return [
        {"role": "system", "content": _get_critic_system_prompt(language, has_reference=False)},
        {"role": "user", "content": user_content},
    ]
