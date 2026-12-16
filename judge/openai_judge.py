"""OpenAI API backend for the Phase 1 pairwise judge."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
from typing import Callable, List, Optional, Tuple

from openai import AuthenticationError, BadRequestError, OpenAI

from prompts.judge import build_judge_messages
from .helpers import parse_judgement
from .judge_base import JudgeBase

_NON_RETRYABLE_ERRORS = (AuthenticationError, BadRequestError, RuntimeError)


class OpenAIJudge(JudgeBase):
    """OpenAI backend for the style-calibrated pairwise judge."""

    DEFAULT_MODEL = "gpt-4.1-mini"
    DEFAULT_MAX_OUTPUT_TOKENS = 1024  # Keeps headroom for GPT-5 reasoning tokens.
    DEFAULT_BATCH_SIZE = 16

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_retries: int = 8,
        base_backoff_s: float = 0.75,
        max_workers: int = 16,
        api_key_env: str = "OPENAI_API_KEY",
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
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(f"{api_key_env} is not set")

        self.client = OpenAI(api_key=api_key)
        self.model = model or self.DEFAULT_MODEL
        self.temperature = float(temperature)
        self.max_retries = int(max_retries)
        self.base_backoff_s = float(base_backoff_s)
        self.max_workers = int(max_workers)

    def _call_once(
        self,
        context: str,
        reference: str,
        candidate_a: str,
        candidate_b: str,
        author_works: Optional[str] = None,
    ) -> Tuple[int, str]:
        request = {
            "model": self.model,
            "messages": build_judge_messages(
                context,
                candidate_a,
                candidate_b,
                author=self.author,
                language=self.language,
                author_works=(self.author_works if author_works is None else author_works),
            ),
            "max_completion_tokens": self.max_output_tokens,
        }
        if self.model.lower().startswith("gpt-5"):
            request["reasoning_effort"] = "low"
        else:
            request["temperature"] = self.temperature

        response = self.client.chat.completions.create(**request)
        text = (response.choices[0].message.content or "").strip()
        if not text and getattr(response.choices[0], "finish_reason", None) == "length":
            raise RuntimeError(
                f"{self.model} exhausted max_completion_tokens="
                f"{self.max_output_tokens} before producing a judgement"
            )
        return parse_judgement(text), text

    def _call_with_retries(
        self,
        context: str,
        reference: str,
        candidate_a: str,
        candidate_b: str,
        author_works: Optional[str] = None,
    ) -> Tuple[int, str]:
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                return self._call_once(
                    context, reference, candidate_a, candidate_b, author_works,
                )
            except _NON_RETRYABLE_ERRORS:
                raise
            except Exception as error:
                last_error = error
                if attempt + 1 < self.max_retries:
                    time.sleep(self.base_backoff_s * (2**attempt))
        raise RuntimeError(
            f"OpenAI judge failed after {self.max_retries} retries: {last_error}"
        )

    def _judge_batch_symmetric(
        self,
        prompts: List[str],
        references: List[str],
        completions_a: List[str],
        completions_b: List[str],
        author_works: Optional[List[str]],
        progress_callback: Optional[Callable[[int], None]],
    ) -> Tuple[List[int], List[str], List[int], List[str]]:
        n = len(prompts)
        decisions_ab: dict[int, int] = {}
        decisions_ba: dict[int, int] = {}
        raw_ab: dict[int, str] = {}
        raw_ba: dict[int, str] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures_ab = {
                pool.submit(
                    self._call_with_retries,
                    prompts[i],
                    references[i],
                    completions_a[i],
                    completions_b[i],
                    author_works[i] if author_works is not None else None,
                ): i
                for i in range(n)
            }
            futures_ba = {
                pool.submit(
                    self._call_with_retries,
                    prompts[i],
                    references[i],
                    completions_b[i],
                    completions_a[i],
                    author_works[i] if author_works is not None else None,
                ): i
                for i in range(n)
            }

            for future in as_completed([*futures_ab, *futures_ba]):
                decision, raw = future.result()
                if future in futures_ab:
                    idx = futures_ab[future]
                    decisions_ab[idx] = decision
                    raw_ab[idx] = raw
                else:
                    idx = futures_ba[future]
                    decisions_ba[idx] = decision
                    raw_ba[idx] = raw
                if progress_callback is not None:
                    progress_callback(1)

        return (
            [decisions_ab[i] for i in range(n)],
            [raw_ab[i] for i in range(n)],
            [decisions_ba[i] for i in range(n)],
            [raw_ba[i] for i in range(n)],
        )
