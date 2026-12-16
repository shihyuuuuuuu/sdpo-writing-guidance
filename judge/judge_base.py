"""Base class for symmetric AB/BA pairwise judges."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Tuple

from .helpers import resolve_symmetric_decisions, validate_pairwise_inputs


class JudgeBase(ABC):
    """Common interface and symmetric AB/BA orchestration for Phase 1 judges.

    Decision convention (relative to original A/B order):
      0  -> candidate A wins
      1  -> candidate B wins
     -1  -> tie, uncertain, or AB/BA order conflict
    """

    DEFAULT_MAX_OUTPUT_TOKENS = 1024
    DEFAULT_BATCH_SIZE = 16

    def __init__(
        self,
        author: str = "Unknown author",
        language: str = "en",
        author_works: str = "",
        max_output_tokens: Optional[int] = None,
    ) -> None:
        self.max_output_tokens = (
            self.DEFAULT_MAX_OUTPUT_TOKENS
            if max_output_tokens is None
            else int(max_output_tokens)
        )
        self.author = author
        self.language = language
        self.author_works = author_works

        # Diagnostic state from the most recent choose_batch_generated() call.
        self.last_raw_outputs: List[str] = []
        self.last_raw_outputs_ab: List[str] = []
        self.last_raw_outputs_ba: List[str] = []
        self.last_decisions_ab: List[int] = []
        self.last_decisions_ba: List[int] = []

    @abstractmethod
    def _judge_batch_symmetric(
        self,
        prompts: List[str],
        references: List[str],
        completions_a: List[str],
        completions_b: List[str],
        author_works: Optional[List[str]],
        progress_callback: Optional[Callable[[int], None]],
    ) -> Tuple[List[int], List[str], List[int], List[str]]:
        """Run one mini-batch in both AB and BA orders, returning ``(d_ab, raw_ab, d_ba, raw_ba)``."""
        raise NotImplementedError

    def choose_batch_generated(
        self,
        prompts: List[str],
        completions_a: List[str],
        completions_b: List[str],
        references: Optional[List[str]] = None,
        author_works: Optional[List[str]] = None,
        batch_size: Optional[int] = None,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> List[int]:
        """Compare candidates by generating and parsing symmetric AB/BA judgements."""
        references = validate_pairwise_inputs(
            prompts, references, completions_a, completions_b,
        )
        if author_works is not None and len(author_works) != len(prompts):
            raise ValueError("author_works must have the same length as prompts")

        effective_batch_size = self.DEFAULT_BATCH_SIZE if batch_size is None else batch_size
        final_decisions: List[int] = []
        self.last_raw_outputs_ab = []
        self.last_raw_outputs_ba = []
        self.last_decisions_ab = []
        self.last_decisions_ba = []

        for start in range(0, len(prompts), effective_batch_size):
            end = min(len(prompts), start + effective_batch_size)
            batch_works = author_works[start:end] if author_works is not None else None
            d_ab, raw_ab, d_ba, raw_ba = self._judge_batch_symmetric(
                prompts[start:end],
                references[start:end],
                completions_a[start:end],
                completions_b[start:end],
                batch_works,
                progress_callback,
            )
            final_decisions.extend(resolve_symmetric_decisions(d_ab, d_ba))
            self.last_raw_outputs_ab.extend(raw_ab)
            self.last_raw_outputs_ba.extend(raw_ba)
            self.last_decisions_ab.extend(d_ab)
            self.last_decisions_ba.extend(d_ba)

        self.last_raw_outputs = self.last_raw_outputs_ab + self.last_raw_outputs_ba
        return final_decisions
