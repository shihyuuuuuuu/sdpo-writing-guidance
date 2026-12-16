"""Local HuggingFace Transformers backend for the Phase 1 pairwise judge."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch
from transformers import PreTrainedModel

from online_sdpo.helpers.model import generate_chat_batch
from prompts.judge import build_judge_messages
from .helpers import parse_judgement
from .judge_base import JudgeBase


class LocalJudge(JudgeBase):
    """Style-calibrated pairwise judge powered by a local CausalLM."""

    DEFAULT_MAX_OUTPUT_TOKENS = 450
    DEFAULT_BATCH_SIZE = 32

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer,
        device: torch.device,
        max_input_tokens: int = 3072,
        max_output_tokens: Optional[int] = None,
        author: str = "Unknown author",
        language: str = "en",
        author_works: str = "",
    ):
        super().__init__(
            author=author,
            language=language,
            author_works=author_works,
            max_output_tokens=max_output_tokens,
        )
        self.model = model.eval()
        self.tok = tokenizer
        self.device = device
        self.max_input_tokens = max_input_tokens
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    @torch.no_grad()
    def _generate_decisions(
        self,
        contexts: List[str],
        references: List[str],
        candidates_a: List[str],
        candidates_b: List[str],
        author_works: Optional[List[str]] = None,
    ) -> Tuple[List[int], List[str]]:
        messages_list = [
            build_judge_messages(
                context,
                candidate_a,
                candidate_b,
                author=self.author,
                language=self.language,
                author_works=(
                    author_works[i] if author_works is not None else self.author_works
                ),
            )
            for i, (context, candidate_a, candidate_b) in enumerate(
                zip(contexts, candidates_a, candidates_b)
            )
        ]
        generated = generate_chat_batch(
            self.model,
            self.tok,
            self.device,
            messages_list,
            self.max_input_tokens,
            self.max_output_tokens,
            temperature=0,
            repetition_penalty=1.0,
        )
        return [parse_judgement(text) for text in generated], generated

    @torch.no_grad()
    def _judge_batch_symmetric(
        self,
        prompts: List[str],
        references: List[str],
        completions_a: List[str],
        completions_b: List[str],
        author_works: Optional[List[str]],
        progress_callback: Optional[Callable[[int], None]],
    ) -> Tuple[List[int], List[str], List[int], List[str]]:
        d_ab, raw_ab = self._generate_decisions(
            prompts, references, completions_a, completions_b, author_works,
        )
        if progress_callback is not None:
            progress_callback(len(prompts))

        d_ba, raw_ba = self._generate_decisions(
            prompts, references, completions_b, completions_a, author_works,
        )
        if progress_callback is not None:
            progress_callback(len(prompts))

        return d_ab, raw_ab, d_ba, raw_ba
