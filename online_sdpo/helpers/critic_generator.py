"""Critique generators (``o``) for Phase 1 self-teacher conditioning."""

from abc import ABC, abstractmethod
import os
import time
from typing import Dict, List, Optional

import torch
from transformers import PreTrainedModel

from online_sdpo.helpers.model import generate_chat_batch
from prompts.critic import build_critic_messages, get_critic_fallback


class CriticGenerator(ABC):
    """Base class for generating surgical critiques ``o`` given ``(x, y, y_ref)``."""

    DEFAULT_TEMPERATURE = 0.7

    def __init__(self, max_new_tokens: int, language: str) -> None:
        self.max_output_tokens = max_new_tokens
        self.temperature = self.DEFAULT_TEMPERATURE
        self.language = language

    def build_messages(
        self, p_context: str, completion: str, p_next_gold: str,
    ) -> List[Dict[str, str]]:
        """Build chat messages for one critique example."""
        return build_critic_messages(
            p_context=p_context,
            completion=completion,
            reference=p_next_gold,
            language=self.language,
        )

    @abstractmethod
    def generate_critiques(
        self, messages_list: List[List[Dict[str, str]]],
    ) -> List[str]:
        """Return one critique string per formatted message list."""
        raise NotImplementedError


class LocalCriticGenerator(CriticGenerator):
    """Critique generator backed by a local HuggingFace CausalLM."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer,
        device: torch.device,
        max_input_tokens: int,
        max_new_tokens: int,
        language: str,
    ):
        super().__init__(max_new_tokens=max_new_tokens, language=language)
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.max_input_tokens = max_input_tokens

    @torch.no_grad()
    def generate_critiques(
        self, messages_list: List[List[Dict[str, str]]],
    ) -> List[str]:
        self.model.eval()
        return generate_chat_batch(
            self.model,
            self.tok,
            self.device,
            messages_list,
            self.max_input_tokens,
            self.max_output_tokens,
            self.temperature,
            repetition_penalty=1.0,
        )


class OpenAICriticGenerator(CriticGenerator):
    """OpenAI-backed critique generator for Phase 1 teacher conditioning."""

    def __init__(
        self,
        model: str,
        max_new_tokens: int,
        language: str,
        max_retries: int = 8,
        base_backoff_s: float = 0.75,
        api_key_env: str = "OPENAI_API_KEY",
    ):
        super().__init__(max_new_tokens=max_new_tokens, language=language)
        from openai import AuthenticationError, BadRequestError, OpenAI

        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(f"{api_key_env} is not set")

        self.client = OpenAI(api_key=api_key)
        self._non_retryable_errors = (AuthenticationError, BadRequestError, RuntimeError)
        self.model = model
        self.max_retries = int(max_retries)
        self.base_backoff_s = float(base_backoff_s)

    def _one_call(self, messages: List[dict]) -> str:
        request = {
            "model": self.model,
            "messages": messages,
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
                f"{self.max_output_tokens} before producing visible critique"
            )
        return text if text else get_critic_fallback(self.language)

    def generate_critiques(
        self, messages_list: List[List[Dict[str, str]]],
    ) -> List[str]:
        outputs: List[str] = []
        for messages in messages_list:
            last_error: Optional[Exception] = None
            for attempt in range(self.max_retries):
                try:
                    outputs.append(self._one_call(messages))
                    break
                except self._non_retryable_errors:
                    raise
                except Exception as error:
                    last_error = error
                    if attempt + 1 < self.max_retries:
                        time.sleep(self.base_backoff_s * (2**attempt))
            else:
                raise RuntimeError(
                    f"OpenAI critique generation failed after {self.max_retries} retries: {last_error}"
                )
        return outputs
