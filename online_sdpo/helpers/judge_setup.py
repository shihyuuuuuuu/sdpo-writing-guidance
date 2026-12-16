"""Factory helpers for initializing pairwise judges and attaching author context."""

from typing import Optional

from transformers import AutoTokenizer

from judge import local_judge, openai_judge
from judge.judge_base import JudgeBase
from .dataset import Dataset, RandomAuthorContextSampler
from .evaluator import Evaluator
from .model import load_model_and_tokenizer


def _attach_author_context_samplers(
    args,
    ds: Dataset,
    evaluator: Evaluator,
    test_evaluator: Optional[Evaluator],
    judge_tok=None,
    fallback_tokenizer=None,
) -> None:
    """Attach optional training-split author context sampler to evaluators."""
    if args.judge_author_context_tokens <= 0:
        return

    if args.judge_api_provider == "local" and judge_tok is not None:
        sampler_tokenizer = judge_tok
    elif fallback_tokenizer is not None:
        sampler_tokenizer = fallback_tokenizer
    else:
        sampler_tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    sampler = RandomAuthorContextSampler(
        ds.train_ds,
        sampler_tokenizer,
        args.judge_author_context_tokens,
        args.seed,
    )
    evaluator.set_author_context_sampler(sampler)
    if test_evaluator is not None:
        test_evaluator.set_author_context_sampler(sampler)

    print(
        f"[EVAL] Judge author context enabled: "
        f"{args.judge_author_context_tokens} tokens/pair, "
        f"source=train split, seed={args.seed}, "
        f"pool_tokens={len(sampler.token_ids)}",
        flush=True,
    )


def build_judge(
    args,
    ds: Dataset,
    evaluator: Evaluator,
    test_evaluator: Optional[Evaluator] = None,
    fallback_tokenizer=None,
) -> JudgeBase:
    """Initialize the pairwise judge and attach optional author context samplers."""
    judge_tok = None

    if args.judge_api_provider == "local":
        print(f"[EVAL] Loading local judge: {args.judge_model}", flush=True)
        judge_hf, judge_tok = load_model_and_tokenizer(args.judge_model, args.judge_gpu)
        judge_hf.eval()
        judge: JudgeBase = local_judge.LocalJudge(
            model=judge_hf,
            tokenizer=judge_tok,
            device=next(judge_hf.parameters()).device,
            max_input_tokens=args.judge_max_input_tokens,
            author=ds.author,
            language=args.language,
        )
    elif args.judge_api_provider == "openai":
        judge = openai_judge.OpenAIJudge(
            model=args.judge_model,
            author=ds.author,
            language=args.language,
        )
    else:
        raise ValueError(f"Invalid judge API provider: {args.judge_api_provider!r}")

    _attach_author_context_samplers(
        args,
        ds,
        evaluator,
        test_evaluator,
        judge_tok=judge_tok,
        fallback_tokenizer=fallback_tokenizer,
    )
    return judge
