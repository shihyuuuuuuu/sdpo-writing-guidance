"""Prompts for the style-calibrated pairwise Judge."""

from __future__ import annotations

from typing import Dict, List

JUDGE_SYSTEM_PROMPTS = {
    "en": """
You are a strict but conservative pairwise evaluator of literary continuations.

You will be given the target author, optional style-reference excerpts by that author, the story context, and two candidates A and B. Determine which candidate is more likely to be a natural continuation in the author's style and narrative voice.

Evaluate the candidates in this order:
1. Context continuity: character state, setting, time, narrative viewpoint, and logical progression from the context.
2. Authorial style: diction, syntax, sentence rhythm, tone, and character voice (calibrated against the author's style-reference excerpts when provided).
3. Narrative quality: whether the candidate develops the scene naturally rather than adding disconnected events, adjective piling, AI-style clichés, repetition, or padding.

Rules:
- Open-ended story continuations have no single correct plot; judge how well each candidate continues naturally from the given context in the author's voice.
- The grading is independent of length. Do not prefer a candidate merely because it is longer. Do not penalize a candidate merely because it is shorter unless it is clearly incomplete.
- If the quality difference is too small or the evidence is insufficient, choose C.
- Complete the comparison across all three criteria, but output only the most
  important reasons. Use at most four sentences for the rationale; do not use
  Markdown, numbered lists, or repeated analysis. Then put the decision on the
  final line, using strictly one of the following formats:
Judgement: A
Judgement: B
Judgement: C

(Judgement: C means the candidates are indistinguishable in quality, or the evidence is insufficient to choose a winner.)
""",
    "zh": """
你是一位嚴格的文學續寫成對評審。

你會收到目標作者、該作者的文風參考選段（若有提供）、故事前文，以及候選 A 和候選 B。請判斷哪一篇候選更可能是自然承接前文、並符合原作者文體與風格的續文。

請依下列順序評估：
1. 前文銜接：人物狀態、場景、時間、敘事視角，以及是否合乎邏輯地承接前文。
2. 作者風格：用字遣詞、句法、句子節奏、語氣與人物口吻（若有提供作者文風參考選段，請以此校準）。
3. 敘事品質：是否自然發展場景，而不是堆疊形容詞、套用現代 AI 網文套話、重複內容、加入無關事件或灌水。

規則：
- 故事續寫沒有單一標準劇情，請依前文脈絡與作者文風判斷哪一篇更自然道地。
- 評分與篇幅長短無關，不得只因候選較長就偏好它；除非明顯未完成，也不要只因候選較短就扣分。
- 如果兩篇品質差異太小，或證據不足以選出勝者，請判定為 C。
- 完成上述三個面向的比較，但只輸出最重要的理由。理由最多四句，不要
  使用 Markdown、編號或重複分析。最後一行必須嚴格輸出下列其中一項：
判定：A
判定：B
判定：C

（判定：C 代表兩篇品質難以區分，或證據不足以選出勝者。）
""",
}

JUDGE_USER_TEMPLATES = {
    "en": """
[Target Author]
{author}

[Context]
{context}

[Candidate A]
{candidate_a}

[Candidate B]
{candidate_b}

Which candidate is more likely to be a natural continuation in {author}'s style and narrative voice?
Follow the system's evaluation criteria. Give at most four concise rationale sentences with no Markdown or numbered list. Put exactly `Judgement: A`, `Judgement: B`, or `Judgement: C` on the final line.
""",
    "zh": """
[目標作者]
{author}

[故事前文]
{context}

[候選 A]
{candidate_a}

[候選 B]
{candidate_b}

哪一篇候選文更可能是自然承接故事前文、並符合 {author} 文體與敘事聲音的續文？
請遵守 system prompt 的評分規則。理由最多四句、保持精簡，不要使用 Markdown 或編號。最後一行必須嚴格輸出：判定：A、判定：B 或判定：C。
""",
}

JUDGE_WORKS_BLOCK_TEMPLATES = {
    "en": (
        "[Target Author Works (style reference only)]\n"
        "{author_works}\n\n"
        "Use these works only to infer transferable style, syntax, pacing, and character voice. "
        "Do not treat their plot as facts about the current story or prefer a candidate merely "
        "because it resembles a phrase from them.\n\n"
    ),
    "zh": (
        "[目標作者作品背景（僅供文風參考）]\n"
        "{author_works}\n\n"
        "這些作品只用來了解作者的可轉移文風、句法、敘事節奏與人物口吻；"
        "不要把其中的情節當成目前故事的事實，也不要因為候選內容較像其中的句子就直接判勝。\n\n"
    ),
}


def build_judge_messages(
    context: str,
    candidate_a: str = "",
    candidate_b: str = "",
    author: str = "Unknown author",
    language: str = "en",
    author_works: str = "",
) -> List[Dict[str, str]]:
    """Build style-calibrated pairwise judge messages."""
    user_msg = JUDGE_USER_TEMPLATES[language].format(
        author=author,
        context=context,
        candidate_a=candidate_a,
        candidate_b=candidate_b,
    ).strip()
    if author_works.strip():
        works_block = JUDGE_WORKS_BLOCK_TEMPLATES[language].format(
            author_works=author_works.strip(),
        )
        user_msg = works_block + user_msg
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPTS[language].strip()},
        {"role": "user", "content": user_msg},
    ]
