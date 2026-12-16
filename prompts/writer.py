"""Prompts for the story-continuation Writer (student, base, teacher, and revision)."""

from __future__ import annotations

import copy
from typing import Dict, List

WRITER_SYSTEM_PROMPTS = {
    "en": """
You are an expert literary assistant. Based on the preceding passage, continue the story with the next complete, natural paragraph while preserving the original author's narrative style, tone, syntax, and pacing.

Rules:
1. Continue seamlessly from the preceding passage as if it were written by the same author.
2. Maintain strong narrative logic, plot continuity, and stylistic coherence with the preceding passage.
3. Target approximately 120-200 words for this short paragraph. Prioritize a complete,
   natural ending over an exact length; do not pad or truncate to reach the target.
4. Continue from the endpoint without recapping the preceding passage. Do not
   introduce an unrelated scene or unprepared characters.
5. Strictly avoid AI-style prose and forced literary ornament:
   - Do NOT force decorative similes/metaphors (e.g. "as if...", "like a...", "a symphony/tapestry/dance of..."), melodramatic physical clichés (e.g. "a smirk playing on his lips", "palpable tension", "a chill ran down his spine"), or empty adverbs ("quietly", "deeply", "meticulously").
   - Do NOT use "not just X, but Y" / "not X—Y" negative parallelism, rigid three-item adjective lists, em-dash pseudo-profound explanations, abstract emotion labels ("a wave of complex emotions washed over him"), or moralizing/summary closing lines.
   - Advance the scene directly through concrete actions, dialogue, and natural sentence rhythm matching the author.
6. Output only the next complete paragraph. Do not add conversational replies,
   titles, explanations, or any other meta-commentary.
""",
    "zh": """
你是一位專業文學助手，請根據故事前文，續寫緊接其後的一個小段落，並維持原作者的敘事風格、語氣、句法結構與節奏。

規則：
1. 讓續文自然銜接前文，用字遣詞、劇情、語調、節奏、風格、人物口吻或敘事邏輯上如同由同一位作者寫成。
2. 維持嚴密的敘事邏輯，以及與前文一致的文體。
3. 目標篇幅約為 120-200 字。以敘事完整、自然收束為優先，不要為了達到字數而灌水、重複或硬截斷。
4. 從前文結尾直接往下續寫，不要重述前文，也不要突然引入沒有鋪陳的新場景或人物。
5. 嚴禁 AI 味句法、硬塞修辭與網文套話：
   - 禁止刻意堆砌比喻與擬人（如動輒使用「彷彿……」、「宛如……」、「如同……」、「空氣彷彿凝固」），也禁止空泛副詞與套語（如「悄然」、「緩緩」、「意味深長」、「嘴角勾起一抹……」、「眼神一凜」、「深吸一口氣」）。
   - 禁止「不是 X，而是 Y」、「這不僅是……更是……」、「與其說是……不如說是……」等對仗解釋句，禁止強迫症式的三連排比形容詞，禁止用破折號在句尾強行下宏大定義。
   - 禁止直白貼情緒標籤（如「心中湧起一股複雜的情緒」、「一絲……在心頭蔓延」）以及在段尾寫總結性金句或說教感收尾；請直接用具體動作、對話與符合原作者節奏的敘事推進情節。
6. 只輸出下一個段落內文；不要加入對話式回覆、標題或任何後設說明。
""",
}

WRITER_USER_TAILS = {
    "en": "\n\nContinue with the next short, complete, natural paragraph:",
    "zh": "\n\n請續寫緊接其後的一個小段落：",
}

WRITER_USER_TEMPLATES = {
    "en": f"Below is the preceding passage:\n\n{{context}}{WRITER_USER_TAILS['en']}",
    "zh": f"以下是故事前文：\n\n{{context}}{WRITER_USER_TAILS['zh']}",
}

AUTHOR_RULES: Dict[str, str] = {
    "金庸": (
        "[作者文體與敘事核心準則：金庸]\n"
        "1. 嚴密承接前文狀態：緊扣前文結尾當下的人物位置、所持兵刃（切勿憑空讓赤手或使杖人物拔劍）、傷勢、武功路數與敘事視角，順勢推進具體互動，絕不突兀跳躍場景。\n"
        "2. 道地古典白話文風：採用傳統武俠「白話夾淺近文言」筆法，善用「當下」、「尋思」、「心念一動」、「豈知」、「微一沉吟」、「冷笑道」、「朗聲道」等自然轉折；引述對話一律用「某某道：『……』」，切勿使用西化倒裝引號（如「『不錯，』他苦笑著搖搖頭，『但……』」）。\n"
        "3. 嚴禁現代 AI 網文套話：絕對不可出現「嘴角勾起一抹笑意」、「目光如炬」、「眼神一凜」、「額角青筋暴起」、「指節泛白」、「身形如鬼魅般」、「空氣彷彿凝固」、「深吸一口氣」等現代網文陳腔濫調。\n"
        "4. 以言行機鋒見性格：透過具體的招式拆解、細微舉止與貼合人物身分的對話機鋒推動情節，保持節奏明快洗鍊、含蓄有餘韻，避免空泛的心理總結或誇張煽情。"
    ),
}

EXEMPLAR_PREFIX_TEMPLATES = {
    "en": (
        "\n\n[Same-Author Style Sample (for diction, syntax, and rhythm ONLY — ignore all names and plot)]\n"
        "{exemplars}"
    ),
    "zh": (
        "\n\n[同作者文風樣本（僅供體會用字遣詞、句法節奏與敘事語氣，切勿套用其中人名與情節）]\n"
        "{exemplars}"
    ),
}

CRITIQUE_BLOCK_TEMPLATES = {
    "en": (
        "\n\n[Editorial Style & Continuity Guidance]\n"
        "{follow_up}\n"
        "Apply the guidance above naturally while continuing directly from the preceding passage:"
    ),
    "zh": (
        "\n\n[文風與前文銜接修訂指引]\n"
        "{follow_up}\n"
        "請自然融入上述修訂方向，直接從故事前文結尾往下續寫下一個小段落："
    ),
}

REFERENCE_BLOCK_TEMPLATES = {
    "en": (
        "\n\nHere is an example continuation written by the original author:\n"
        "{reference}\n\n"
        "Now write a natural, complete continuation of your own in the same "
        "style, tone, and pacing, without copying or mentioning the example above:"
    ),
    "zh": (
        "\n\n以下是原作者的續寫範例：\n"
        "{reference}\n\n"
        "現在請參考上述範例的文風、語氣與敘事節奏，自己寫出緊接前文的一個自然完整段落"
        "（不要直接照抄或提及上述範例）："
    ),
}

REVISION_PREFIX_TEMPLATES = {
    "en": (
        "Preceding passage:\n\n{context}\n\n"
        "[Previous Draft (for reference only; write a better continuation)]\n{draft}\n\n"
    ),
    "zh": (
        "以下是故事前文：\n\n{context}\n\n"
        "[前次草稿（僅供參考，請寫出更佳版本）]\n{draft}\n\n"
    ),
}

REVISION_FALLBACK_TAILS = {
    "en": "Continue directly from the preceding passage with the next short paragraph:",
    "zh": "請直接從故事前文結尾往下續寫下一個小段落：",
}


def get_author_rule(author: str = "") -> str:
    """Return author-specific writing rules from ``AUTHOR_RULES[author]``."""
    return AUTHOR_RULES.get(author.strip(), "").strip()


def _format_writer_system_prompt(
    language: str,
    author_rule: str = "",
) -> str:
    """Assemble the writer system prompt with optional explicit author rules."""
    system_content = WRITER_SYSTEM_PROMPTS[language].strip()
    rule = author_rule.strip()
    return f"{system_content}\n\n{rule}" if rule else system_content


def _append_to_system(messages: List[Dict[str, str]], block: str) -> None:
    """Append *block* to the first system message, or insert one if absent."""
    if not block.strip():
        return
    sys_idx = next((i for i, m in enumerate(messages) if m["role"] == "system"), -1)
    if sys_idx >= 0:
        messages[sys_idx]["content"] = messages[sys_idx]["content"].rstrip() + block
    else:
        messages.insert(0, {"role": "system", "content": block.strip()})


def _strip_writer_tail(content: str, language: str) -> str:
    """Strip the default continuation prompt tail before appending teacher blocks."""
    tail = WRITER_USER_TAILS.get(language, "")
    if tail and content.endswith(tail):
        return content[: -len(tail)]
    return content


def build_writer_messages(
    p_context: str,
    language: str = "en",
    author: str = "",
    author_rule: str = "",
) -> List[Dict[str, str]]:
    """Build Writer messages (shared by Base, Student, and Teacher prefix)."""
    del author  # Reserved for caller clarity; author rules are passed explicitly.
    return [
        {"role": "system", "content": _format_writer_system_prompt(language, author_rule)},
        {"role": "user", "content": WRITER_USER_TEMPLATES[language].format(context=p_context.strip())},
    ]


def build_writer_teacher_messages(
    messages: List[Dict[str, str]],
    reference: str = "",
    language: str = "en",
    teacher_mode: str = "p_next",
    exemplars: str = "",
    critique: str = "",
) -> List[Dict[str, str]]:
    """Build Writer self-teacher messages according to ``teacher_mode``."""
    conditional = copy.deepcopy(messages)
    user_idx = next(
        (i for i in range(len(conditional) - 1, -1, -1) if conditional[i]["role"] == "user"),
        -1,
    )
    if user_idx < 0:
        return conditional

    if teacher_mode == "p_next":
        base_user = _strip_writer_tail(conditional[user_idx]["content"], language)
        conditional[user_idx]["content"] = base_user + REFERENCE_BLOCK_TEMPLATES[language].format(
            reference=reference.strip(),
        )
        return conditional

    if teacher_mode in ("exemplar", "exemplar_critique") and exemplars.strip():
        _append_to_system(
            conditional,
            EXEMPLAR_PREFIX_TEMPLATES[language].format(exemplars=exemplars.strip()),
        )

    if teacher_mode in ("critique", "exemplar_critique") and critique.strip():
        base_user = _strip_writer_tail(conditional[user_idx]["content"], language)
        conditional[user_idx]["content"] = base_user + CRITIQUE_BLOCK_TEMPLATES[language].format(
            follow_up=critique.strip(),
        )

    return conditional


def build_writer_revision_messages(
    p_context: str,
    y_bad: str,
    critique: str = "",
    language: str = "zh",
    author: str = "",
    author_rule: str = "",
) -> List[Dict[str, str]]:
    """Build Writer revision messages conditioned on a draft and optional critique."""
    del author  # Reserved for caller clarity; author rules are passed explicitly.
    user_content = REVISION_PREFIX_TEMPLATES[language].format(
        context=p_context.strip(),
        draft=y_bad.strip(),
    )
    if critique.strip():
        user_content += CRITIQUE_BLOCK_TEMPLATES[language].format(follow_up=critique.strip()).lstrip()
    else:
        user_content += REVISION_FALLBACK_TAILS[language]

    return [
        {"role": "system", "content": _format_writer_system_prompt(language, author_rule)},
        {"role": "user", "content": user_content},
    ]
