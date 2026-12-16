"""Unified CLI + .env argument parsing for online SDPO evaluation.

Precedence (highest to lowest):
    1. Explicit CLI flags (e.g. ``--lr 5e-6 --loss_mode jsd``)
    2. Environment variables / ``.env`` file in repository root
    3. Built-in defaults
"""

import argparse
from datetime import datetime
import os
from pathlib import Path
from typing import Optional, Sequence

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    val = os.environ.get(name)
    return val if val not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return int(val) if val not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    return float(val) if val not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val in (None, ""):
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments with automatic .env fallback and derived paths."""
    load_dotenv(REPO_ROOT / ".env", override=False)

    p = argparse.ArgumentParser(
        description="Evaluate OnlineSDPOUpdater on dataset prompts (.env + CLI overrides)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model & Judge
    p.add_argument("--model", type=str, default=_env("MODEL", "Qwen/Qwen3.5-9B"))
    p.add_argument("--judge_model", type=str, default=_env("JUDGE_MODEL", "Qwen/Qwen3.5-9B"))
    p.add_argument(
        "--judge_api_provider", type=str,
        default=_env("JUDGE_API_PROVIDER", "local"),
        choices=["local", "openai"],
    )

    # Training & SDPO loss
    p.add_argument("--lr", type=float, default=_env_float("LR", 2e-6))
    p.add_argument(
        "--scheduler_type", choices=["linear", "cosine"],
        default=_env("SCHEDULER_TYPE", "cosine"),
    )
    p.add_argument("--warmup_steps", type=int, default=_env_int("WARMUP_STEPS", 5))
    p.add_argument("--min_lr_ratio", type=float, default=_env_float("MIN_LR_RATIO", 0.1))
    p.add_argument(
        "--loss_mode", type=str,
        default=_env("LOSS_MODE", "full_distillation"),
        choices=["sft", "simple_signal", "full_distillation", "opsd_forward_kl_clip", "jsd"],
    )
    p.add_argument("--jsd_beta", type=float, default=_env_float("JSD_BETA", 0.5))
    p.add_argument(
        "--teacher_mode", type=str,
        default=_env("TEACHER_MODE", "p_next"),
        choices=["p_next", "exemplar", "critique", "exemplar_critique"],
    )
    p.add_argument(
        "--teacher_exemplar_tokens", type=int,
        default=_env_int("TEACHER_EXEMPLAR_TOKENS", 1600),
    )
    p.add_argument(
        "--use_author_rule",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("USE_AUTHOR_RULE", False),
    )
    p.add_argument("--max_grad_norm", type=float, default=_env_float("MAX_GRAD_NORM", 0.3))
    p.add_argument("--temperature", type=float, default=_env_float("TEMPERATURE", 0.7))
    p.add_argument("--train_n", type=int, default=_env_int("TRAIN_N", 720))
    p.add_argument("--eval_n", type=int, default=_env_int("EVAL_N", 100))
    p.add_argument("--eval_every", type=int, default=_env_int("EVAL_EVERY", 3))
    p.add_argument("--batch_size", type=int, default=_env_int("BATCH_SIZE", 16))
    p.add_argument("--seed", type=int, default=_env_int("SEED", 4772))

    # Sequence lengths & Judge context
    p.add_argument("--max_input_tokens", type=int, default=_env_int("MAX_INPUT_TOKENS", 2048))
    p.add_argument("--max_new_tokens", type=int, default=_env_int("MAX_NEW_TOKENS", 1024))
    p.add_argument(
        "--judge_max_input_tokens", type=int,
        default=_env_int("JUDGE_MAX_INPUT_TOKENS", 4096),
    )
    p.add_argument(
        "--judge_author_context_tokens", type=int,
        default=_env_int("JUDGE_AUTHOR_CONTEXT_TOKENS", 0),
    )

    # Data (train/val/test auto-derived from --data_dir)
    p.add_argument("--data_dir", type=str, default=_env("DATA_DIR", "./data/金庸/context_4"))
    p.add_argument("--language", type=str, default=_env("LANGUAGE", "zh"))

    # GPU & vLLM
    p.add_argument("--model_gpu", type=int, default=_env_int("MODEL_GPU", 0))
    p.add_argument("--judge_gpu", type=int, default=_env_int("JUDGE_GPU", 1))
    p.add_argument(
        "--model_vllm",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("MODEL_VLLM", False),
    )
    p.add_argument("--vllm_gpu", type=int, default=_env_int("VLLM_GPU", 1))
    p.add_argument("--vllm_gpu_mem", type=float, default=_env_float("VLLM_GPU_MEM", 0.5))

    # Output & Checkpoints
    p.add_argument("--run_id", type=str, default=_env("RUN_ID", ""))
    p.add_argument(
        "--save_best_checkpt",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("SAVE_BEST_CHECKPT", True),
    )

    args = p.parse_args(argv)
    args.max_decay_steps = max(1, (args.train_n + args.batch_size - 1) // args.batch_size)

    # Derive dataset split paths from --data_dir.
    args.train_jsonl = os.path.join(args.data_dir, "train.jsonl")
    args.val_jsonl = os.path.join(args.data_dir, "validation.jsonl")
    candidate_test = os.path.join(args.data_dir, "test.jsonl")
    args.test_jsonl = candidate_test if os.path.isfile(candidate_test) else ""

    # Derive run_id, eval_dir, checkpt_dir cleanly.
    if not args.run_id:
        args.run_id = f"eval-online-sdpo-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    args.eval_dir = str(REPO_ROOT / "eval" / args.run_id)
    output_root = _env("OUTPUT_ROOT", "/shareData/shihyu/outputs")
    args.checkpt_dir = os.path.join(output_root, args.run_id)
    return args
