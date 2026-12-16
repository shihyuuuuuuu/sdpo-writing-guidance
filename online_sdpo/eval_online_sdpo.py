"""
Automated evaluation of OnlineSDPOUpdater on dataset prompts.

For each training prompt, generate a response and use the dataset's actual
next paragraph as the teacher-side reference context. The collected
interactions are averaged into batched SDPO updates. Periodically evaluates
the current model against the pre-training baseline using a judge.

Usage:
    .venv/bin/python -m online_sdpo.eval_online_sdpo \
        --data_dir ./data/金庸/context_4 \
        --loss_mode jsd \
        --teacher_mode exemplar_critique \
        --run_id my-phase1-run
"""
import os
import random
import time

import numpy as np
import torch

from prompts.writer import build_writer_messages
from .helpers.dataset import Dataset, load_datasets
from .helpers.evaluator import Evaluator
from .helpers.judge_setup import build_judge
from .helpers.logging import log_token_debug, print_run_banner, print_train_step
from .helpers.parse_args import parse_args
from .helpers.record import append_jsonl, save_summary
from .helpers.report import record_run_end, record_run_start
from .helpers.teacher import TeacherSignalProvider
from .online_sdpo_updater import OnlineSDPOUpdater
from .online_sdpo_updater_config import OnlineSDPOConfig


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_train_batch(
    batch_start: int,
    batch_end: int,
    args,
    ds: Dataset,
    updater: OnlineSDPOUpdater,
    teacher: TeacherSignalProvider,
    train_steps_path: str,
    token_debug_path: str,
) -> dict:
    """Generate responses, prepare teacher signals, run one SDPO batch update, and log metrics."""
    batch_indices = list(range(batch_start, batch_end))
    batch_examples = [ds.train_ds[i] for i in batch_indices]

    p_contexts = [ex["p_context"].strip() for ex in batch_examples]
    p_nexts = [ex["p_next"].strip() for ex in batch_examples]
    writer_chats = [
        build_writer_messages(
            p_context, args.language, author=ds.author, author_rule=ds.author_rule,
        )
        for p_context in p_contexts
    ]

    if args.loss_mode == "sft":
        responses = [""] * len(writer_chats)
        gen_time = 0.0
    else:
        print("Generating assistant responses......")
        t0 = time.time()
        responses = updater.generate_responses_batch(writer_chats)
        gen_time = time.time() - t0

    exemplars_list, critiques_list, critic_time = teacher.prepare(
        p_contexts, responses, p_nexts,
    )
    gen_time += critic_time

    if batch_start == 0:
        teacher.log_first_example(
            writer_chats[0], p_nexts[0], exemplars_list[0], critiques_list[0],
        )

    batch_interactions = [
        {
            "messages_before_response": messages,
            "assistant_response": response,
            "p_next": p_next,
            "p_context": p_context,
            "exemplars": exemp,
            "critique": crit,
            "dataset_index": dataset_index,
        }
        for messages, response, p_context, p_next, exemp, crit, dataset_index in zip(
            writer_chats, responses, p_contexts, p_nexts,
            exemplars_list, critiques_list, batch_indices,
        )
    ]

    metrics = updater.train_batch(batch_interactions)
    token_debug = metrics.pop("token_debug", None)
    for interaction in batch_interactions:
        interaction.pop("messages_before_response", None)

    metrics["gen_time_s"] = round(gen_time, 2)
    metrics["interactions_seen"] = batch_end
    metrics["interactions"] = batch_interactions

    if token_debug is not None:
        log_token_debug(
            token_debug_path, metrics["step"], batch_end, batch_interactions, token_debug,
        )

    append_jsonl(train_steps_path, metrics)
    print_train_step(metrics)
    return metrics


def main():
    args = parse_args()
    _set_global_seed(args.seed)
    os.makedirs(args.eval_dir, exist_ok=True)
    print_run_banner(args)

    train_steps_path = os.path.join(args.eval_dir, "train_steps.jsonl")
    token_debug_path = os.path.join(args.eval_dir, "token_debug.jsonl")
    best_ckpt_dir = os.path.join(args.checkpt_dir, "best_phase1")
    if os.path.isfile(train_steps_path):
        print(
            f"[WARN] Reusing existing eval_dir ({args.eval_dir}); new logs will append "
            f"to existing JSONL files. Use a unique --run_id for clean runs.",
            flush=True,
        )

    # ── 1. Load datasets & build config using actual train split length ──
    ds = load_datasets(args)
    args.max_decay_steps = max(1, (len(ds.train_ds) + args.batch_size - 1) // args.batch_size)
    config = OnlineSDPOConfig.from_args(args)

    # ── 2. Initialize updater & evaluators ──
    print("[EVAL] Initializing OnlineSDPOUpdater...", flush=True)
    updater = OnlineSDPOUpdater(config)
    evaluator = Evaluator.from_args(args, ds.eval_ds, ds, best_ckpt_dir)
    test_evaluator = (
        Evaluator.from_args(
            args,
            ds.test_ds,
            ds,
            best_ckpt_dir,
            eval_dir=os.path.join(args.eval_dir, "test"),
            allow_save_best=False,
        )
        if ds.test_ds is not None
        else None
    )
    save_summary(args, config, ds.train_ds, ds.eval_ds)
    record_run_start(args.eval_dir)

    run_status = "completed"
    run_error = None
    try:
        # ── 3. Generate pre-training baselines ──
        evaluator.run_baseline(updater, label="EVAL")
        if test_evaluator is not None:
            test_evaluator.run_baseline(updater, label="TEST")

        # ── 4. Initialize judge, gold ceiling & teacher signals ──
        judge = build_judge(
            args,
            ds,
            evaluator,
            test_evaluator,
            fallback_tokenizer=updater.tokenizer,
        )
        evaluator.evaluate_gold_ceiling(updater, args.seed, judge, split_name="val")
        if test_evaluator is not None:
            test_evaluator.evaluate_gold_ceiling(updater, args.seed, judge, split_name="test")

        teacher = TeacherSignalProvider.from_args(args, ds, updater.tokenizer, judge=judge)

        # ── 5. Training loop ──
        print(
            f"\n[EVAL] Starting training loop ({len(ds.train_ds)} interactions, "
            f"batch_size={args.batch_size}, loss_mode={args.loss_mode}, "
            f"teacher_mode={args.teacher_mode})...\n",
            flush=True,
        )
        for batch_start in range(0, len(ds.train_ds), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(ds.train_ds))
            metrics = _run_train_batch(
                batch_start=batch_start,
                batch_end=batch_end,
                args=args,
                ds=ds,
                updater=updater,
                teacher=teacher,
                train_steps_path=train_steps_path,
                token_debug_path=token_debug_path,
            )
            if args.eval_every > 0 and metrics["step"] % args.eval_every == 0:
                evaluator.evaluate(metrics["step"], batch_end, updater, args.seed, judge)

        # ── 6. Final evaluation, checkpointing & held-out test ──
        final_step = updater.step
        if args.eval_every > 0 and final_step % args.eval_every != 0:
            evaluator.evaluate(final_step, len(ds.train_ds), updater, args.seed, judge)

        if test_evaluator is not None:
            test_evaluator.evaluate_best_checkpoint(
                updater=updater,
                final_step=final_step,
                interactions_seen=len(ds.train_ds),
                seed=args.seed,
                judge=judge,
            )
    except KeyboardInterrupt:
        run_status = "interrupted"
        raise
    except Exception as exc:
        run_status = "failed"
        run_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record_run_end(args.eval_dir, status=run_status, error=run_error)


if __name__ == "__main__":
    main()
