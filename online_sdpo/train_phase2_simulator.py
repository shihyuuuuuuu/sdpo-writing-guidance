#!/usr/bin/env python3
"""Phase 2: Style-Aligned Feedback / User Simulator Training (pi_phi).

Trains a reference-free writing mentor pi_phi(o | x, y_bad) by extracting
style & narrative preferences from the frozen Phase 1 model pi_theta:

  1. Student pi_phi (GPU 0, QLoRA) samples K contrast critiques o_1..o_K
     (plus 1 held-out target rollout o_student in contrast_jsd mode) given (x, y_bad).
  2. Frozen Phase 1 pi_theta (GPU 1, bf16 + Phase 1 LoRA) scores each critique:
       r_k = mean_logprob(p_next | x, y_bad, o_k) - mean_logprob(p_next | x, y_bad)
  3. Updates pi_phi via:
       - contrast_jsd: Teacher conditions on sorted {(o_k, r_k)} and distills
         token-level logits onto held-out o_student via Full-Vocab Generalized JSD.
       - grpo: Group-Relative Policy Optimization on the K rollouts with Schulman k3 KL.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from online_sdpo.helpers.loss import _compute_token_logprobs, jsd_loss
from online_sdpo.helpers.record import append_jsonl
from online_sdpo.helpers.report import record_run_end, record_run_start
from online_sdpo.online_sdpo_updater import OnlineSDPOUpdater
from online_sdpo.online_sdpo_updater_config import OnlineSDPOConfig
from prompts.critic import (
    build_critic_messages,
    build_critic_teacher_messages,
    get_critic_fallback,
)
from prompts.writer import (
    build_writer_messages,
    build_writer_revision_messages,
    get_author_rule,
)


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Phase1RewardScorer:
    """Frozen Phase 1 pi_theta scorer on a dedicated GPU."""

    def __init__(
        self,
        base_model_name: str,
        adapter_path: str,
        gpu: str,
        language: str = "zh",
        author: str = "",
        author_rule: str = "",
    ):
        self.device = torch.device(f"cuda:{gpu}")
        self.language = language
        self.author = author
        self.author_rule = author_rule
        print(
            f"[PHASE2 REWARD] Loading frozen Phase 1 pi_theta "
            f"({base_model_name} + {adapter_path}) on {self.device}...",
            flush=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device)
        if adapter_path and os.path.isdir(adapter_path):
            self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False)
        else:
            raise FileNotFoundError(f"Phase 1 adapter directory not found: {adapter_path}")
        self.model.eval()
        print("[PHASE2 REWARD] Scorer ready.", flush=True)

    def _render_ids(self, messages: List[Dict[str, str]]) -> List[int]:
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.no_grad()
    def mean_target_logprob(
        self,
        p_context: str,
        y_bad: str,
        p_next: str,
        critique: str = "",
        max_prompt_tokens: int = 3072,
    ) -> float:
        msgs = build_writer_revision_messages(
            p_context=p_context,
            y_bad=y_bad,
            critique=critique,
            language=self.language,
            author=self.author,
            author_rule=self.author_rule,
        )
        prompt_ids = self._render_ids(msgs)
        if len(prompt_ids) > max_prompt_tokens:
            prompt_ids = prompt_ids[-max_prompt_tokens:]

        comp_ids = self.tokenizer.encode(p_next.strip(), add_special_tokens=False)
        if not comp_ids:
            return 0.0

        full_ids = prompt_ids + comp_ids
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        logits = self.model(input_ids=input_ids, use_cache=False).logits[0]
        p_len = len(prompt_ids)
        shift_logits = logits[p_len - 1 : p_len + len(comp_ids) - 1].float()
        log_probs = F.log_softmax(shift_logits, dim=-1)
        target = torch.tensor(comp_ids, dtype=torch.long, device=self.device)
        token_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        return float(token_lp.mean().item())

    @torch.no_grad()
    def score_critiques(
        self,
        p_context: str,
        y_bad: str,
        p_next: str,
        critiques: List[str],
    ) -> Tuple[float, List[float]]:
        """Return ``(base_lp, [r_1, ..., r_m])`` for a list of critiques on one item."""
        base_lp = self.mean_target_logprob(p_context, y_bad, p_next, critique="")
        rewards = [
            self.mean_target_logprob(p_context, y_bad, p_next, critique=c) - base_lp
            for c in critiques
        ]
        return base_lp, rewards


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _select_raw_train_rows(
    train_source: str,
    max_items: int,
    seed: int,
    draft_cache: str = "",
) -> Tuple[List[Dict[str, Any]], bool]:
    """Load pre-cached base drafts or deterministically sampled raw dataset rows.

    Returns ``(rows, is_cached)``. Rejects Phase 1 ``train_steps.jsonl`` files
    whose ``assistant_response`` entries come from the trained student rather
    than the untouched base model.
    """
    source_path = draft_cache if (draft_cache and os.path.isfile(draft_cache)) else train_source
    rows = _read_jsonl(source_path)
    if not rows:
        raise ValueError(f"Empty training source: {source_path}")

    sample = rows[0]
    if "interactions" in sample:
        raise ValueError(
            f"{source_path} looks like a Phase 1 train_steps.jsonl whose completions "
            "come from the trained Phase 1 student rather than the base model. "
            "Pass a raw dataset train.jsonl (or a cached base-draft JSONL with 'y_bad')."
        )

    if "y_bad" in sample:
        cached = [
            {
                "p_context": r["p_context"].strip(),
                "p_next": r["p_next"].strip(),
                "y_bad": r["y_bad"].strip(),
            }
            for r in rows
            if r.get("p_context") and r.get("p_next") and r.get("y_bad")
        ]
        if max_items > 0:
            cached = cached[:max_items]
        print(f"[PHASE2 DATA] Loaded {len(cached)} cached base drafts from {source_path}.", flush=True)
        return cached, True

    valid_raw = [r for r in rows if r.get("p_context") and r.get("p_next")]
    rng = random.Random(seed)
    rng.shuffle(valid_raw)
    if max_items > 0:
        valid_raw = valid_raw[:max_items]
    return valid_raw, False


def _generate_base_drafts(
    raw_rows: List[Dict[str, Any]],
    updater: OnlineSDPOUpdater,
    language: str,
    author_rule: str = "",
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    chunk_size: int = 16,
) -> List[Dict[str, str]]:
    """Generate clean ``y_bad`` drafts using the untouched frozen base model."""
    items: List[Dict[str, str]] = []
    with updater.base_model_context():
        for start in range(0, len(raw_rows), chunk_size):
            chunk = raw_rows[start : start + chunk_size]
            chats = [
                build_writer_messages(
                    r["p_context"],
                    language=language,
                    author=(r.get("metadata") or {}).get("author", ""),
                    author_rule=author_rule,
                )
                for r in chunk
            ]
            drafts = updater.generate_responses_batch(
                chats, max_new_tokens=max_new_tokens, temperature=temperature,
            )
            for r, d in zip(chunk, drafts):
                items.append({
                    "p_context": r["p_context"].strip(),
                    "p_next": r["p_next"].strip(),
                    "y_bad": d.strip(),
                })
    return items


def load_phase2_val_items(
    val_file: str,
    eval_completions_file: str,
    eval_n: int,
    updater: OnlineSDPOUpdater,
    language: str = "zh",
    author_rule: str = "",
    seed: int = 1510,
    draft_max_new_tokens: int = 512,
) -> List[Dict[str, str]]:
    val_rows = [r for r in _read_jsonl(val_file) if r.get("p_context") and r.get("p_next")]
    val_by_ctx = {r["p_context"].strip(): r for r in val_rows}

    items: List[Dict[str, str]] = []
    if eval_completions_file and os.path.isfile(eval_completions_file):
        with open(eval_completions_file, encoding="utf-8") as f:
            first = f.readline()
        if first.strip():
            comps = json.loads(first).get("completions", [])
            for c in comps:
                ctx = (c.get("prompt") or "").strip()
                base_y = (c.get("baseline") or "").strip()
                if ctx in val_by_ctx and base_y:
                    items.append({
                        "p_context": ctx,
                        "p_next": val_by_ctx[ctx]["p_next"].strip(),
                        "y_bad": base_y,
                    })
                    if len(items) >= eval_n:
                        break
        if items:
            print(f"[PHASE2 DATA] Loaded {len(items)} validation items aligned by exact p_context.", flush=True)
            return items

    rng = random.Random(seed)
    rng.shuffle(val_rows)
    selected = val_rows[:eval_n]
    print(f"[PHASE2 DATA] Generating {len(selected)} deterministic base validation drafts...", flush=True)
    return _generate_base_drafts(
        selected,
        updater,
        language=language,
        author_rule=author_rule,
        max_new_tokens=draft_max_new_tokens,
        temperature=0.0,
    )


def evaluate_simulator(
    step: int,
    updater: OnlineSDPOUpdater,
    scorer: Phase1RewardScorer,
    val_items: List[Dict[str, str]],
    eval_dir: Path,
    language: str = "zh",
    temperature: float = 0.0,
) -> Dict[str, Any]:
    t0 = time.time()
    chats = [
        build_critic_messages(it["p_context"], it["y_bad"], language=language)
        for it in val_items
    ]
    critiques: List[str] = []
    for start in range(0, len(chats), 16):
        critiques.extend(
            updater.generate_responses_batch(
                chats[start : start + 16],
                max_new_tokens=updater.config.max_new_tokens,
                temperature=temperature,
            )
        )

    rewards = []
    records = []
    for idx, (it, crit) in enumerate(zip(val_items, critiques)):
        _, rs = scorer.score_critiques(it["p_context"], it["y_bad"], it["p_next"], [crit])
        r_val = rs[0]
        rewards.append(r_val)
        records.append({
            "index": idx,
            "reward": round(r_val, 6),
            "critique": crit,
            "y_bad": it["y_bad"],
        })

    n = max(len(rewards), 1)
    pos_count = sum(1 for r in rewards if r > 0.0)
    avg_chars = sum(len(c) for c in critiques) / n
    metrics = {
        "step": step,
        "n": len(rewards),
        "val_r_mean": sum(rewards) / n,
        "val_pos_rate": 100.0 * pos_count / n,
        "val_pos_count": pos_count,
        "avg_critique_chars": round(avg_chars, 1),
        "eval_time_s": round(time.time() - t0, 1),
    }

    append_jsonl(str(eval_dir / "eval_metrics.jsonl"), metrics)
    append_jsonl(str(eval_dir / "val_samples.jsonl"), {"step": step, "samples": records[:10]})

    print(
        f"\n[PHASE2 EVAL | step={step}] val_r_mean={metrics['val_r_mean']:+.5f} | "
        f"pos_rate={metrics['val_pos_rate']:.1f}% ({pos_count}/{len(rewards)}) | "
        f"avg_chars={metrics['avg_critique_chars']} | time={metrics['eval_time_s']}s",
        flush=True,
    )
    for sample in records[:2]:
        print(
            f"  [Sample #{sample['index']} | r={sample['reward']:+.4f}] {sample['critique']}",
            flush=True,
        )
    print("", flush=True)
    return metrics


def grpo_example_loss(
    updater: OnlineSDPOUpdater,
    x_text: str,
    candidates: List[str],
    rewards: List[float],
    kl_coef: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Group-Relative Policy Optimization (GRPO) loss on K on-policy rollouts."""
    r_t = torch.tensor(rewards, dtype=torch.float32)
    std = r_t.std()
    if std < 1e-6:
        advs = torch.zeros_like(r_t)
    else:
        advs = (r_t - r_t.mean()) / (std + 1e-6)

    total_loss = None
    logps_list = []
    kls_list = []
    valid_k = 0
    for cand, adv in zip(candidates, advs.tolist()):
        text = cand.rstrip()
        if not text:
            continue
        if updater.tokenizer.eos_token is not None:
            text += updater.tokenizer.eos_token
        comp_ids = updater.tokenizer([text], add_special_tokens=False, return_tensors="pt")["input_ids"]

        with updater.teacher_context():
            with torch.no_grad():
                ref_lp, _, _ = _compute_token_logprobs(updater, x_text, comp_ids, need_grad=False, need_logits=False)

        stu_lp, mask, _ = _compute_token_logprobs(updater, x_text, comp_ids, need_grad=True, need_logits=False)
        mask_f = mask.float()
        tok_n = mask_f.sum().clamp(min=1.0)
        # Schulman k3 unbiased KL estimator: exp(ref - stu) - (ref - stu) - 1
        diff = (ref_lp - stu_lp).clamp(min=-10.0, max=10.0)
        per_tok_kl = torch.exp(diff) - diff - 1.0
        pg_term = -float(adv) * stu_lp + kl_coef * per_tok_kl
        cand_loss = (pg_term * mask_f).sum() / tok_n
        total_loss = cand_loss if total_loss is None else (total_loss + cand_loss)
        logps_list.append(float((stu_lp.detach() * mask_f).sum().item() / tok_n.item()))
        kls_list.append(float((per_tok_kl.detach() * mask_f).sum().item() / tok_n.item()))
        valid_k += 1

    if total_loss is None or valid_k == 0:
        zero = sum(p.sum() * 0.0 for p in updater.model.parameters() if p.requires_grad)
        return zero, {"loss_val": 0.0, "kl_mean": 0.0, "policy_logp_mean": 0.0}

    mean_loss = total_loss / valid_k
    return mean_loss, {
        "loss_val": float(mean_loss.detach().item()),
        "kl_mean": sum(kls_list) / len(kls_list),
        "policy_logp_mean": sum(logps_list) / len(logps_list),
    }


def save_student_adapter(updater: OnlineSDPOUpdater, save_dir: Path, meta: Dict[str, Any]) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    updater.save_adapter(str(save_dir / "adapter"))
    with open(save_dir / "selection.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Phase 2 User Simulator (pi_phi)")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument(
        "--phase1_adapter",
        required=True,
        help="Path to frozen Phase 1 LoRA adapter (pi_theta) used for reward scoring",
    )
    parser.add_argument(
        "--init_adapter",
        default="",
        help="Optional LoRA adapter path to warm-start student pi_phi",
    )
    parser.add_argument(
        "--kl_ref_adapter",
        default="",
        help="Optional frozen LoRA adapter for teacher / KL reference (empty = untouched base model)",
    )
    parser.add_argument(
        "--train_source",
        default=str(REPO_ROOT / "data/金庸/context_4/train.jsonl"),
        help="Raw dataset train.jsonl or cached base-draft JSONL containing y_bad",
    )
    parser.add_argument(
        "--draft_cache",
        default="",
        help="Optional JSONL path to load/save generated base y_bad drafts for reuse across runs",
    )
    parser.add_argument(
        "--val_file",
        default=str(REPO_ROOT / "data/金庸/context_4/validation.jsonl"),
    )
    parser.add_argument(
        "--eval_completions",
        default="",
        help="Optional Phase 1 eval_completions.jsonl to reuse base validation drafts",
    )
    parser.add_argument("--run_id", default="phase2-simulator")
    parser.add_argument("--output_root", default="/shareData/shihyu/outputs")
    parser.add_argument("--student_gpu", default="0")
    parser.add_argument("--scorer_gpu", default="1")
    parser.add_argument("--language", default="zh")
    parser.add_argument(
        "--use_author_rule",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include writer-level AUTHOR_RULES in base drafts and Phase 1 reward scorer",
    )
    parser.add_argument(
        "--update_mode",
        choices=["contrast_jsd", "grpo"],
        default="grpo",
        help="grpo = group-relative policy optimization; contrast_jsd = OPSD in-context contrast + JSD",
    )
    parser.add_argument("--num_candidates", type=int, default=4, help="K rollouts per item")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--train_n", type=int, default=400)
    parser.add_argument("--eval_n", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--warmup_steps", type=int, default=2)
    parser.add_argument("--jsd_beta", type=float, default=0.5)
    parser.add_argument("--kl_coef", type=float, default=0.05, help="KL penalty coefficient for GRPO")
    parser.add_argument(
        "--min_best_reward",
        type=float,
        default=None,
        help="Optional contrast_jsd filter: skip items whose max candidate reward is below this threshold",
    )
    parser.add_argument("--contrast_temp", type=float, default=0.85)
    parser.add_argument("--student_temp", type=float, default=0.7)
    parser.add_argument("--eval_temp", type=float, default=0.0)
    parser.add_argument("--draft_temp", type=float, default=0.7)
    parser.add_argument("--draft_max_new_tokens", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=180)
    parser.add_argument("--seed", type=int, default=1510)
    return parser.parse_args()


def _run_phase2_step(
    step_idx: int,
    total_steps: int,
    batch: List[Dict[str, str]],
    args: argparse.Namespace,
    updater: OnlineSDPOUpdater,
    scorer: Phase1RewardScorer,
    eval_dir: Path,
) -> Dict[str, Any]:
    """Run one Phase 2 rollout -> reward scoring -> student update step."""
    t_step = time.time()
    B = len(batch)
    K = args.num_candidates

    # 1. Sample K contrast rollouts + (for contrast_jsd) 1 held-out target rollout per item
    student_chats = [
        build_critic_messages(it["p_context"], it["y_bad"], language=args.language)
        for it in batch
    ]
    contrast_prompts = [chat for chat in student_chats for _ in range(K)]
    contrast_outs: List[str] = []
    for s in range(0, len(contrast_prompts), 16):
        contrast_outs.extend(
            updater.generate_responses_batch(
                contrast_prompts[s : s + 16],
                max_new_tokens=args.max_new_tokens,
                temperature=args.contrast_temp,
            )
        )

    if args.update_mode == "contrast_jsd":
        target_outs = updater.generate_responses_batch(
            student_chats,
            max_new_tokens=args.max_new_tokens,
            temperature=args.student_temp,
        )
    else:
        target_outs = [""] * B
    gen_time = round(time.time() - t_step, 1)

    # 2. Score rollouts via frozen Phase 1 pi_theta
    t_score = time.time()
    item_cands: List[List[str]] = []
    item_rewards: List[List[float]] = []
    target_rewards: List[float] = []
    for idx, it in enumerate(batch):
        cands_k = contrast_outs[idx * K : (idx + 1) * K]
        to_score = cands_k + ([target_outs[idx]] if args.update_mode == "contrast_jsd" else [])
        _, rs = scorer.score_critiques(it["p_context"], it["y_bad"], it["p_next"], to_score)
        item_cands.append(cands_k)
        item_rewards.append(rs[:K])
        if args.update_mode == "contrast_jsd":
            target_rewards.append(rs[K])
        else:
            target_rewards.append(sum(rs[:K]) / max(len(rs[:K]), 1))
    score_time = round(time.time() - t_score, 1)

    # 3. Compute OPSD In-Context Contrast JSD (or GRPO) & update LoRA
    t_upd = time.time()
    step_losses: List[float] = []
    step_signals: List[float] = []
    logged_interactions: List[Dict[str, Any]] = []
    eos = updater.tokenizer.eos_token or ""
    fallback = get_critic_fallback(args.language)

    active_indices = [
        idx
        for idx in range(B)
        if args.update_mode != "contrast_jsd"
        or args.min_best_reward is None
        or max(item_rewards[idx]) >= args.min_best_reward
    ]
    denom = max(len(active_indices), 1)
    skipped_items = B - len(active_indices)

    with updater.training_mode():
        updater.optimizer.zero_grad(set_to_none=True)
        for idx, it in enumerate(batch):
            cands_k, rs_k = item_cands[idx], item_rewards[idx]
            if idx in active_indices:
                x_text = updater.tokenizer.apply_chat_template(
                    student_chats[idx], tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                if args.update_mode == "contrast_jsd":
                    xo_msgs = build_critic_teacher_messages(
                        it["p_context"], it["y_bad"], list(zip(cands_k, rs_k)), language=args.language,
                    )
                    xo_text = updater.tokenizer.apply_chat_template(
                        xo_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                    # Held-out target rollout only (never fall back to cands_k[0] inside xo_msgs)
                    comp_text = (target_outs[idx].rstrip() or fallback) + eos
                    comp_ids = updater.tokenizer(
                        [comp_text], add_special_tokens=False, return_tensors="pt",
                    )["input_ids"]
                    loss, m = jsd_loss(updater, x_text, xo_text, comp_ids)
                    (loss / denom).backward()
                    step_losses.append(float(loss.detach().item()))
                    step_signals.append(float(m["signal_mean"]))
                else:
                    loss, m = grpo_example_loss(
                        updater, x_text, cands_k, rs_k, kl_coef=args.kl_coef,
                    )
                    (loss / denom).backward()
                    step_losses.append(m["loss_val"])
                    step_signals.append(m["kl_mean"])

            logged_interactions.append({
                "y_bad": it["y_bad"],
                "target_critique": target_outs[idx] if args.update_mode == "contrast_jsd" else cands_k[0],
                "target_reward": round(target_rewards[idx], 6),
                "used_for_update": idx in active_indices,
                "candidates": [
                    {"critique": c, "reward": round(r, 6)} for c, r in zip(cands_k, rs_k)
                ],
            })

        if active_indices:
            grad_norm, lr_now = updater.optimizer_step()
        else:
            grad_norm = 0.0
            lr_now = float(updater.optimizer.param_groups[0]["lr"])

    updater.step += 1
    upd_time = round(time.time() - t_upd, 1)

    all_rs = [r for rs in item_rewards for r in rs]
    max_rs = [max(rs) for rs in item_rewards]
    min_rs = [min(rs) for rs in item_rewards]
    step_log = {
        "step": step_idx,
        "update_mode": args.update_mode,
        "loss": round(sum(step_losses) / max(len(step_losses), 1), 5),
        "signal_or_kl": round(sum(step_signals) / max(len(step_signals), 1), 5),
        "grad_norm": round(grad_norm, 4),
        "lr": lr_now,
        "active_items": len(active_indices),
        "skipped_items": skipped_items,
        "train_r_target_mean": round(sum(target_rewards) / len(target_rewards), 5),
        "train_r_cand_mean": round(sum(all_rs) / len(all_rs), 5),
        "train_r_best_mean": round(sum(max_rs) / len(max_rs), 5),
        "train_r_spread_mean": round(sum(mx - mn for mx, mn in zip(max_rs, min_rs)) / B, 5),
        "gen_time_s": gen_time,
        "score_time_s": score_time,
        "upd_time_s": upd_time,
        "interactions": logged_interactions,
    }
    append_jsonl(str(eval_dir / "train_steps.jsonl"), step_log)
    print(
        f"[STEP {step_idx}/{total_steps}] loss={step_log['loss']:.4f} | "
        f"sig={step_log['signal_or_kl']:+.4f} | gnorm={step_log['grad_norm']:.3f} | "
        f"active={len(active_indices)}/{B} | "
        f"r_stu={step_log['train_r_target_mean']:+.4f} | "
        f"r_best={step_log['train_r_best_mean']:+.4f} (spread={step_log['train_r_spread_mean']:.4f}) | "
        f"t={gen_time}+{score_time}+{upd_time}s",
        flush=True,
    )
    return step_log


def main():
    args = parse_args()
    _set_global_seed(args.seed)

    eval_dir = REPO_ROOT / "eval" / args.run_id
    eval_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.output_root) / args.run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    raw_or_cached_train, is_cached = _select_raw_train_rows(
        args.train_source, args.train_n, seed=args.seed, draft_cache=args.draft_cache,
    )
    total_steps = max(1, (len(raw_or_cached_train) + args.batch_size - 1) // args.batch_size)

    cfg = OnlineSDPOConfig(
        model=args.model,
        loss_mode="jsd",
        jsd_beta=args.jsd_beta,
        fixed_teacher=True,
        init_adapter=args.init_adapter or "",
        teacher_adapter=args.kl_ref_adapter or "",
        model_gpu=str(args.student_gpu),
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_decay_steps=total_steps,
        warmup_steps=min(args.warmup_steps, max(0, total_steps - 1)),
        max_input_tokens=4096,
        max_new_tokens=args.max_new_tokens,
        temperature=args.student_temp,
        language=args.language,
        checkpoint_dir=str(ckpt_dir),
    )

    with open(eval_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {"args": vars(args), "total_steps": total_steps, "actual_train_n": len(raw_or_cached_train)},
            f,
            ensure_ascii=False,
            indent=2,
        )
    record_run_start(eval_dir, repo_root=REPO_ROOT)

    run_status = "completed"
    run_error = None
    try:
        author = ""
        val_preview = _read_jsonl(args.val_file)
        if val_preview:
            author = (val_preview[0].get("metadata") or {}).get("author", "")
        author_rule = get_author_rule(author=author) if args.use_author_rule else ""
        print(
            f"[PHASE2] Author={author!r} | use_author_rule={args.use_author_rule} "
            f"(active={bool(author_rule)}) | mode={args.update_mode} | seed={args.seed}",
            flush=True,
        )

        updater = OnlineSDPOUpdater(cfg)
        scorer = Phase1RewardScorer(
            base_model_name=args.model,
            adapter_path=args.phase1_adapter,
            gpu=str(args.scorer_gpu),
            language=args.language,
            author=author,
            author_rule=author_rule,
        )

        if is_cached:
            train_items = raw_or_cached_train
        else:
            print(
                f"[PHASE2 DATA] Generating {len(raw_or_cached_train)} clean base y_bad drafts...",
                flush=True,
            )
            train_items = _generate_base_drafts(
                raw_or_cached_train,
                updater,
                language=args.language,
                author_rule=author_rule,
                max_new_tokens=args.draft_max_new_tokens,
                temperature=args.draft_temp,
            )
            cache_out = Path(args.draft_cache) if args.draft_cache else (eval_dir / "train_y_bad_cache.jsonl")
            _write_jsonl(cache_out, train_items)
            print(f"[PHASE2 DATA] Saved base draft cache -> {cache_out}", flush=True)

        val_items = load_phase2_val_items(
            args.val_file,
            args.eval_completions,
            args.eval_n,
            updater,
            language=args.language,
            author_rule=author_rule,
            seed=args.seed,
            draft_max_new_tokens=args.draft_max_new_tokens,
        )
        print(
            f"[PHASE2] Loaded {len(train_items)} train items, {len(val_items)} val items ({total_steps} steps).",
            flush=True,
        )

        best_eval = evaluate_simulator(
            0, updater, scorer, val_items, eval_dir, language=args.language, temperature=args.eval_temp,
        )
        best_val_r = best_eval["val_r_mean"]
        save_student_adapter(updater, ckpt_dir / "best_phase2", best_eval)

        step_idx = 0
        for batch_start in range(0, len(train_items), args.batch_size):
            batch = train_items[batch_start : batch_start + args.batch_size]
            if not batch:
                break
            step_idx += 1
            _run_phase2_step(step_idx, total_steps, batch, args, updater, scorer, eval_dir)

            if step_idx % args.eval_every == 0 or step_idx == total_steps:
                ev = evaluate_simulator(
                    step_idx, updater, scorer, val_items, eval_dir,
                    language=args.language, temperature=args.eval_temp,
                )
                if ev["val_r_mean"] >= best_val_r:
                    best_val_r = ev["val_r_mean"]
                    save_student_adapter(updater, ckpt_dir / "best_phase2", ev)
                    print(
                        f"[PHASE2] Saved new best_phase2 adapter "
                        f"(val_r_mean={best_val_r:+.5f}) -> {ckpt_dir / 'best_phase2'}",
                        flush=True,
                    )

        save_student_adapter(updater, ckpt_dir / "last_phase2", {"step": step_idx})
        print(f"[PHASE2] Training finished! Outputs in {eval_dir} and {ckpt_dir}", flush=True)
    except KeyboardInterrupt:
        run_status = "interrupted"
        raise
    except Exception as exc:
        run_status = "failed"
        run_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record_run_end(eval_dir, status=run_status, error=run_error)


if __name__ == "__main__":
    main()
