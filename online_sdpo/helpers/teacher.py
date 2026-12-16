"""Teacher-side privileged signal preparation (author exemplars and surgical critiques)."""

import re
import time
from typing import Dict, List, Optional, Tuple

from judge.local_judge import LocalJudge
from prompts.writer import build_writer_teacher_messages
from .critic_generator import (
    CriticGenerator,
    LocalCriticGenerator,
    OpenAICriticGenerator,
)
from .dataset import Dataset, RandomAuthorContextSampler
from .logging import print_first_example


def sanitize_critique(critique: str, draft: str, language: str = "zh") -> str:
    """Strip verbatim quoted spans from the draft to prevent teacher induction-head copying."""
    if not critique or not draft:
        return critique
    placeholder = "該處措辭" if language == "zh" else "that phrasing"

    def _replace_match(m: re.Match) -> str:
        inner = m.group(1).strip()
        if len(inner) >= 2 and inner in draft:
            return placeholder
        return m.group(0)

    cleaned = re.sub(r"[「『\"“]([^」』\"”]{2,40})[」』\"”]", _replace_match, critique)
    return cleaned.strip()


def _build_critic_generator(args, judge=None) -> Optional[CriticGenerator]:
    """Build the optional surgical critic generator, sharing the local judge model when possible."""
    needs_critic = (
        args.loss_mode != "sft"
        and args.teacher_mode in ("critique", "exemplar_critique")
    )
    if not needs_critic:
        return None

    if args.judge_api_provider == "local":
        if not isinstance(judge, LocalJudge):
            raise ValueError("Local critic generator requires a LocalJudge instance")
        print("[EVAL] Sharing local Judge model as plot-free surgical Critic.", flush=True)
        return LocalCriticGenerator(
            model=judge.model,
            tokenizer=judge.tok,
            device=judge.device,
            max_input_tokens=4096,
            max_new_tokens=256,
            language=args.language,
        )

    print(f"[EVAL] Using OpenAI surgical Critic ({args.judge_model}).", flush=True)
    return OpenAICriticGenerator(
        model=args.judge_model,
        max_new_tokens=512,
        language=args.language,
    )


class TeacherSignalProvider:
    """Prepares optional exemplar and critique signals for Phase 1 self-teacher updates."""

    def __init__(
        self,
        loss_mode: str,
        teacher_mode: str,
        language: str,
        exemplar_sampler: Optional[RandomAuthorContextSampler] = None,
        critic: Optional[CriticGenerator] = None,
    ):
        self.loss_mode = loss_mode
        self.teacher_mode = teacher_mode
        self.language = language
        self.exemplar_sampler = exemplar_sampler
        self.critic = critic

    @classmethod
    def from_args(
        cls,
        args,
        ds: Dataset,
        tokenizer,
        judge=None,
    ) -> "TeacherSignalProvider":
        """Build a TeacherSignalProvider configured from CLI arguments."""
        exemplar_sampler = None
        if args.loss_mode != "sft" and args.teacher_mode in ("exemplar", "exemplar_critique"):
            exemplar_sampler = RandomAuthorContextSampler(
                ds.full_train_ds,
                tokenizer,
                args.teacher_exemplar_tokens,
                args.seed + 777,
            )
            print(
                f"[EVAL] Teacher exemplar conditioning enabled: "
                f"{args.teacher_exemplar_tokens} tokens/example",
                flush=True,
            )
        critic = _build_critic_generator(args, judge=judge)
        return cls(
            loss_mode=args.loss_mode,
            teacher_mode=args.teacher_mode,
            language=args.language,
            exemplar_sampler=exemplar_sampler,
            critic=critic,
        )

    def prepare(
        self,
        p_contexts: List[str],
        responses: List[str],
        p_nexts: List[str],
    ) -> Tuple[List[str], List[str], float]:
        """Return ``(exemplars_list, critiques_list, critic_time_s)`` for a batch."""
        n = len(p_contexts)
        exemplars_list = (
            [
                self.exemplar_sampler.sample_non_overlapping(pc, pn)
                for pc, pn in zip(p_contexts, p_nexts)
            ]
            if self.exemplar_sampler is not None
            else [""] * n
        )

        if self.critic is None:
            return exemplars_list, [""] * n, 0.0

        t0 = time.time()
        critic_msgs = [
            self.critic.build_messages(pc, resp, pn)
            for pc, resp, pn in zip(p_contexts, responses, p_nexts)
        ]
        raw_critiques = self.critic.generate_critiques(critic_msgs)
        critiques_list = [
            sanitize_critique(c, r, self.language)
            for c, r in zip(raw_critiques, responses)
        ]
        return exemplars_list, critiques_list, time.time() - t0

    def log_first_example(
        self,
        u_messages: List[Dict[str, str]],
        p_next: str,
        exemplar: str,
        critique: str,
    ) -> None:
        """Print the first teacher prompt and reference signal for debugging."""
        if self.loss_mode == "sft":
            return
        teacher_messages = build_writer_teacher_messages(
            u_messages,
            reference=p_next,
            language=self.language,
            teacher_mode=self.teacher_mode,
            exemplars=exemplar,
            critique=critique,
        )
        print_first_example(teacher_messages, critique or p_next)
