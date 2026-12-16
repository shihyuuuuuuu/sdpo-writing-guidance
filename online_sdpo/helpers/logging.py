"""Console and JSONL logging helpers for online SDPO training and evaluation."""

from typing import Any, Dict, List

from .record import append_jsonl


def print_run_banner(args) -> None:
    """Print the effective run configuration after applying .env and CLI overrides."""
    print(
        f"=== EVAL ONLINE SDPO ({args.run_id}) ===\n"
        f"  Model:      {args.model} (vLLM={args.model_vllm})\n"
        f"  Judge:      {args.judge_model} ({args.judge_api_provider}, "
        f"author_ctx={args.judge_author_context_tokens} tok)\n"
        f"  Training:   loss={args.loss_mode}  teacher={args.teacher_mode}  "
        f"author_rule={args.use_author_rule}  "
        f"lr={args.lr}  batch={args.batch_size}  train_n={args.train_n}  "
        f"eval_n={args.eval_n}  eval_every={args.eval_every}  seed={args.seed}\n"
        f"  Data:       {args.data_dir} ({args.language})\n"
        f"  Outputs:    eval={args.eval_dir}  ckpt={args.checkpt_dir}\n",
        flush=True,
    )


def print_first_example(chat: Any, feedback: str) -> None:
    print("=" * 60, flush=True)
    print("[DEBUG] Teacher reference — first example", flush=True)
    print(f"  FULL FORMATTED INPUT:\n{chat}", flush=True)
    print(f"  PRIVILEGED INFORMATION:\n{feedback}", flush=True)
    print("=" * 60, flush=True)


def print_train_step(metrics: Dict[str, Any]) -> None:
    step = metrics["step"]
    loss = metrics.get("loss", 0.0)
    logp = metrics.get("policy_logp_mean", 0.0)
    train_t = metrics.get("train_time_s", 0.0)
    print(
        f"[STEP {step:4d}] batch={metrics['batch_size']} "
        f"loss={loss:.6f}  policy_logp={logp:.4f}  "
        f"gen={metrics['gen_time_s']:.1f}s  "
        f"train={train_t:.1f}s",
        flush=True,
    )


def log_token_debug(
    path: str,
    step: int,
    interactions_seen: int,
    interactions: List[Dict[str, Any]],
    token_debug: Any,
) -> None:
    debug_interactions = [
        {
            key: interaction[key]
            for key in ("p_context", "critique", "dataset_index")
            if key in interaction
        }
        for interaction in interactions
    ]
    append_jsonl(
        path,
        {
            "step": step,
            "interactions_seen": interactions_seen,
            "interactions": debug_interactions,
            "token_debug": token_debug,
        },
    )


def print_eval_result(metrics: Dict[str, Any], gen_time: float, judge_time: float) -> None:
    wr = metrics.get("winrate_a", float("nan"))
    se = metrics.get("se", float("nan"))
    wr_inc_ties = (metrics["wins_a"] + 0.5 * metrics["ties"]) / max(metrics["n"], 1) * 100.0
    tie_detail = ""
    if "true_ties" in metrics and "order_conflicts" in metrics:
        tie_detail = f" (true_tie={metrics['true_ties']} conflict={metrics['order_conflicts']})"
    nll_detail = ""
    if "gold_nll" in metrics:
        delta = metrics.get("gold_nll_delta", 0.0)
        nll_detail = f"  gold_nll={metrics['gold_nll']:.4f} (Δ={delta:+.4f})"
    print(
        f"[EVAL @ step {metrics['step']}] winrate={wr:.1f}% ±{se:.1f}  "
        f"wins={metrics['wins_a']} losses={metrics['wins_b']} "
        f"ties={metrics['ties']}{tie_detail}  "
        f"wr_inc_ties={wr_inc_ties:.1f}%{nll_detail}  "
        f"gen={gen_time:.1f}s  judge={judge_time:.1f}s",
        flush=True,
    )
