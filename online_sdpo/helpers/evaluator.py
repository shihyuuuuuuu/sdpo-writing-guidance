"""Evaluation, baseline generation, best-checkpoint selection, and pairwise metrics."""

import json
import math
import os
import shutil
import tempfile
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from judge.helpers import summarize_symmetric_outcomes
from prompts.writer import build_writer_messages
from .dataset import Dataset, RandomAuthorContextSampler
from .logging import print_eval_result
from .loss import _compute_token_logprobs
from .record import append_jsonl
from ..online_sdpo_updater import OnlineSDPOUpdater


class Evaluator:
    """Evaluates an OnlineSDPOUpdater against its pre-training baseline."""

    def __init__(
        self,
        eval_ds,
        lang: str,
        max_new_tokens: int,
        temperature: float,
        eval_dir: str,
        best_checkpoint_dir: str,
        author_context_sampler: Optional[RandomAuthorContextSampler] = None,
        allow_save_best: bool = True,
        author: str = "",
        author_rule: str = "",
    ):
        os.makedirs(eval_dir, exist_ok=True)
        self.p_contexts: List[str] = [ex["p_context"].strip() for ex in eval_ds]
        self.p_nexts: List[str] = [ex["p_next"].strip() for ex in eval_ds]
        self.chats: List[List[Dict[str, str]]] = [
            build_writer_messages(c, lang, author=author, author_rule=author_rule)
            for c in self.p_contexts
        ]
        self.base_completions: List[str] = []
        self.baseline_gold_nll: Optional[float] = None
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.eval_dir = eval_dir
        self.best_checkpoint_dir = best_checkpoint_dir
        self.allow_save_best = allow_save_best
        self.author_context_sampler: Optional[RandomAuthorContextSampler] = None
        self.fixed_author_works: List[str] = []
        self._best_score = self._load_best_score()
        if author_context_sampler is not None:
            self.set_author_context_sampler(author_context_sampler)

    @classmethod
    def from_args(
        cls,
        args,
        eval_ds,
        ds: Dataset,
        best_checkpoint_dir: str,
        *,
        eval_dir: Optional[str] = None,
        allow_save_best: bool = True,
    ) -> "Evaluator":
        """Create an Evaluator from CLI args and a loaded Dataset bundle."""
        return cls(
            eval_ds=eval_ds,
            lang=args.language,
            max_new_tokens=args.max_new_tokens,
            temperature=0,
            eval_dir=eval_dir or args.eval_dir,
            best_checkpoint_dir=best_checkpoint_dir,
            allow_save_best=allow_save_best,
            author=ds.author,
            author_rule=ds.author_rule,
        )

    @property
    def baseline_avg_len(self) -> float:
        return sum(len(c) for c in self.base_completions) / max(len(self.base_completions), 1)

    def set_author_context_sampler(self, sampler: Optional[RandomAuthorContextSampler]) -> None:
        self.author_context_sampler = sampler
        self.fixed_author_works = (
            [sampler.sample() for _ in self.p_contexts] if sampler is not None else []
        )

    def run_baseline(self, updater: OnlineSDPOUpdater, label: str = "EVAL") -> None:
        """Generate untouched base-policy baseline completions and gold NLL."""
        prompt_desc = "held-out test baseline" if label == "TEST" else "baseline completions"
        print(f"[{label}] Generating {prompt_desc} ({len(self.chats)} prompts)...", flush=True)
        t0 = time.time()
        with updater.base_model_context():
            self.base_completions = self.generate_completions(updater)
            self.baseline_gold_nll = self.compute_gold_nll(updater)
        print(
            f"[{label}] Baseline took {time.time() - t0:.1f}s  "
            f"avg_len={self.baseline_avg_len:.0f} chars  "
            f"gold_nll={self.baseline_gold_nll:.4f}",
            flush=True,
        )

    def generate_completions(self, updater: OnlineSDPOUpdater, batch_size: int = 32) -> List[str]:
        """Generate completions for all eval prompts using the current model."""
        completions: List[str] = []
        for start in range(0, len(self.chats), batch_size):
            completions.extend(
                updater.generate_responses_batch(
                    self.chats[start:start + batch_size],
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                )
            )
        return completions

    @torch.no_grad()
    def compute_gold_nll(self, updater: OnlineSDPOUpdater) -> float:
        """Compute mean per-token NLL of held-out p_next continuations."""
        updater._enter_inference_mode()
        total_nll, total_tokens = 0.0, 0
        eos = updater.tokenizer.eos_token or ""
        for chat, p_next in zip(self.chats, self.p_nexts):
            x_text = updater.tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            target_ids = updater.tokenizer(
                [p_next.rstrip() + eos], add_special_tokens=False, return_tensors="pt",
            )["input_ids"]
            logps, mask, _ = _compute_token_logprobs(
                updater, x_text, target_ids, need_grad=False, need_logits=False,
            )
            mask_f = mask.float()
            total_nll += float((-logps * mask_f).sum().item())
            total_tokens += int(mask_f.sum().item())
        return total_nll / max(total_tokens, 1)

    def evaluate(
        self,
        step: int,
        interactions_seen: int,
        updater: OnlineSDPOUpdater,
        seed: int,
        judge,
        *,
        require_vllm_step_match: bool = True,
    ) -> None:
        """Evaluate current model against baseline, save records, and update best checkpoint."""
        if updater.config.model_vllm:
            self._check_vllm_adapter(step, updater, require_step_match=require_vllm_step_match)

        torch.cuda.empty_cache()
        gold_nll = self.compute_gold_nll(updater)

        print(f"\n[EVAL @ step {step}] Generating eval completions...", flush=True)
        t_gen = time.time()
        current_completions = self.generate_completions(updater)
        gen_time = time.time() - t_gen

        current_avg_len = sum(len(c) for c in current_completions) / max(len(current_completions), 1)
        print(
            f"[EVAL @ step {step}] avg_len={current_avg_len:.0f} chars "
            f"(baseline={self.baseline_avg_len:.0f})",
            flush=True,
        )

        print(f"[EVAL @ step {step}] Running judge ({len(self.p_contexts)} comparisons)...", flush=True)
        t_judge = time.time()
        metrics = self._run_judge(
            judge, current_completions, bootstrap_seed=seed, progress_desc=f"Judge step {step}",
        )
        judge_time = time.time() - t_judge

        metrics.update(
            step=step,
            interactions_seen=interactions_seen,
            eval_gen_time_s=round(gen_time, 1),
            judge_time_s=round(judge_time, 1),
            current_avg_tokens=round(self._avg_tokens(current_completions, updater.tokenizer), 2),
            baseline_avg_tokens=round(self._avg_tokens(self.base_completions, updater.tokenizer), 2),
            gold_nll=round(gold_nll, 6),
            gold_ppl=round(math.exp(min(gold_nll, 20.0)), 4),
            **self._author_context_meta(),
        )
        if self.baseline_gold_nll is not None:
            metrics["baseline_gold_nll"] = round(self.baseline_gold_nll, 6)
            metrics["gold_nll_delta"] = round(self.baseline_gold_nll - gold_nll, 6)

        append_jsonl(os.path.join(self.eval_dir, "eval_metrics.jsonl"), metrics)
        print_eval_result(metrics, gen_time, judge_time)
        append_jsonl(
            os.path.join(self.eval_dir, "eval_completions.jsonl"),
            self._build_eval_record(metrics, judge, current_completions),
        )
        if self.allow_save_best and updater.config.save_best_checkpt:
            self._save_best_checkpoint(metrics, updater, seed)

    def evaluate_gold_ceiling(
        self,
        updater: OnlineSDPOUpdater,
        seed: int,
        judge,
        split_name: str = "val",
    ) -> Dict:
        """Evaluate author gold continuations (p_next) against baseline completions."""
        print(
            f"\n[GOLD CEILING - {split_name}] Running judge "
            f"({len(self.p_contexts)} comparisons: author gold vs baseline)...",
            flush=True,
        )
        t_judge = time.time()
        metrics = self._run_judge(
            judge, self.p_nexts, bootstrap_seed=seed, progress_desc=f"Judge gold ({split_name})",
        )
        judge_time = time.time() - t_judge

        gold_avg_tokens = self._avg_tokens(self.p_nexts, updater.tokenizer)
        baseline_avg_tokens = self._avg_tokens(self.base_completions, updater.tokenizer)
        winrate_incl_ties = metrics["winrate_a_including_ties"]

        metrics.update(
            split=split_name,
            comparison="author_gold_vs_baseline",
            winrate_a_incl_ties=round(winrate_incl_ties, 2),
            judge_time_s=round(judge_time, 1),
            gold_avg_tokens=round(gold_avg_tokens, 2),
            baseline_avg_tokens=round(baseline_avg_tokens, 2),
            **self._author_context_meta(),
        )

        out_path = os.path.join(self.eval_dir, "gold_ceiling_metrics.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
            f.write("\n")

        print(
            f"[GOLD CEILING - {split_name}] "
            f"winrate={metrics['winrate_a']:.1f}% ± {metrics['se']:.1f}% "
            f"(incl. ties={winrate_incl_ties:.1f}%) | "
            f"W/L/T={metrics['wins_a']}/{metrics['wins_b']}/{metrics['ties']} | "
            f"gold_tok={gold_avg_tokens:.1f}, base_tok={baseline_avg_tokens:.1f} | "
            f"saved → {out_path}",
            flush=True,
        )
        return metrics

    def evaluate_best_checkpoint(
        self,
        updater: OnlineSDPOUpdater,
        final_step: int,
        interactions_seen: int,
        seed: int,
        judge,
    ) -> None:
        """Load the best saved LoRA adapter (if available) and run evaluation."""
        best_adapter_dir = os.path.join(self.best_checkpoint_dir, "adapter")
        eval_step = final_step
        selection_path = os.path.join(self.best_checkpoint_dir, "selection.json")
        if updater.config.use_lora and os.path.isdir(best_adapter_dir):
            updater.load_adapter(best_adapter_dir)
            if os.path.isfile(selection_path):
                with open(selection_path, encoding="utf-8") as sf:
                    eval_step = int(json.load(sf).get("best_step", final_step))
        print(
            f"\n[TEST] Evaluating best Phase 1 checkpoint (step {eval_step}) "
            f"on held-out test set ({len(self.chats)} prompts)...",
            flush=True,
        )
        self.evaluate(
            eval_step,
            interactions_seen,
            updater,
            seed,
            judge,
            require_vllm_step_match=False,
        )

    # ── Internal helpers ──

    @staticmethod
    def _avg_tokens(completions: List[str], tokenizer) -> float:
        if not completions:
            return 0.0
        encoded = tokenizer(
            completions, add_special_tokens=False, padding=False, truncation=False,
        )["input_ids"]
        return sum(len(ids) for ids in encoded) / len(encoded)

    def _author_context_meta(self) -> Dict:
        if self.author_context_sampler is None:
            return {}
        return {
            "judge_author_context_tokens": self.author_context_sampler.tokens,
            "judge_author_context_seed": self.author_context_sampler.seed,
            "judge_author_context_source": "train_split",
        }

    def _run_judge(
        self,
        judge,
        current_completions: List[str],
        bootstrap_seed: Optional[int] = None,
        progress_desc: Optional[str] = None,
    ) -> Dict:
        progress = tqdm(
            total=2 * len(self.p_contexts),
            desc=progress_desc or "Judging",
            unit="judgement",
            dynamic_ncols=True,
            leave=False,
        )
        try:
            decisions = judge.choose_batch_generated(
                prompts=self.p_contexts,
                completions_a=current_completions,
                completions_b=self.base_completions,
                author_works=self.fixed_author_works or None,
                progress_callback=progress.update,
            )
        finally:
            progress.close()
        metrics = compute_metrics(
            decisions,
            bootstrap_seed=bootstrap_seed,
            decisions_ab=getattr(judge, "last_decisions_ab", None),
            decisions_ba=getattr(judge, "last_decisions_ba", None),
        )
        metrics["decisions"] = decisions
        return metrics

    def _build_eval_record(
        self, eval_metrics: Dict, judge, current_completions: List[str],
    ) -> Dict:
        limit = min(100, len(self.p_contexts))
        decisions = eval_metrics.get("decisions", [])
        raw_ab = getattr(judge, "last_raw_outputs_ab", [])
        raw_ba = getattr(judge, "last_raw_outputs_ba", [])
        dec_ab = getattr(judge, "last_decisions_ab", [])
        dec_ba = getattr(judge, "last_decisions_ba", [])
        return {
            "step": eval_metrics["step"],
            "completions": [
                {
                    "prompt": p,
                    "current": c,
                    "baseline": b,
                    "judge": {
                        "ab_raw": raw_ab[i] if i < len(raw_ab) else "",
                        "ba_raw": raw_ba[i] if i < len(raw_ba) else "",
                        "ab_decision": dec_ab[i] if i < len(dec_ab) else None,
                        "ba_decision": dec_ba[i] if i < len(dec_ba) else None,
                        "final_decision": decisions[i] if i < len(decisions) else None,
                    },
                }
                for i, (p, c, b) in enumerate(
                    zip(self.p_contexts[:limit], current_completions[:limit], self.base_completions[:limit])
                )
            ],
        }

    def _check_vllm_adapter(
        self,
        step: int,
        updater: OnlineSDPOUpdater,
        *,
        require_step_match: bool = True,
    ) -> None:
        adapter_path = updater._latest_lora_path
        request_id = updater._lora_request_id
        adapter_saved = adapter_path is not None and all(
            os.path.isfile(os.path.join(adapter_path, name))
            for name in ("adapter_config.json", "adapter_model.safetensors")
        )
        stale = (request_id != step) if require_step_match else (request_id <= 0)
        if not adapter_saved or stale:
            raise RuntimeError(
                f"[EVAL @ step {step}] vLLM LoRA adapter is missing or stale "
                f"(path={adapter_path!r}, request_id={request_id}). "
                "Refusing to evaluate the base model as current."
            )

    def _load_best_score(self) -> Optional[float]:
        selection_path = os.path.join(self.best_checkpoint_dir, "selection.json")
        if not os.path.isfile(selection_path):
            return None
        with open(selection_path, encoding="utf-8") as f:
            return float(json.load(f).get("score"))

    def _save_best_checkpoint(
        self, eval_metrics: Dict, updater: OnlineSDPOUpdater, seed: int,
    ) -> bool:
        n = eval_metrics.get("n", 0)
        if not isinstance(n, int) or n <= 0:
            return False
        score = (eval_metrics["wins_a"] - eval_metrics["wins_b"]) / n
        if self._best_score is not None and score <= self._best_score:
            return False

        selection = {
            "best_step": eval_metrics["step"],
            "wins_a": eval_metrics["wins_a"],
            "wins_b": eval_metrics["wins_b"],
            "ties": eval_metrics["ties"],
            "score": score,
            "learning_rate": updater.optimizer.param_groups[0]["lr"],
            "base_model": updater.config.model,
            "loss_mode": updater.config.loss_mode,
            "seed": seed,
            "language": updater.config.language,
        }
        parent_dir = os.path.dirname(self.best_checkpoint_dir)
        os.makedirs(parent_dir, exist_ok=True)
        staging_dir = tempfile.mkdtemp(prefix=".best_phase1-", dir=parent_dir)
        try:
            if updater.config.use_lora:
                updater.save_adapter(os.path.join(staging_dir, "adapter"))
            with open(os.path.join(staging_dir, "selection.json"), "w", encoding="utf-8") as f:
                json.dump(selection, f, ensure_ascii=False, indent=2)
                f.write("\n")
            if os.path.isdir(self.best_checkpoint_dir):
                shutil.rmtree(self.best_checkpoint_dir)
            os.replace(staging_dir, self.best_checkpoint_dir)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        self._best_score = score
        print(
            f"[EVAL @ step {eval_metrics['step']}] New best Phase 1 model "
            f"(score={score:.4f}) saved → {self.best_checkpoint_dir}",
            flush=True,
        )
        return True


def bootstrap_prop_se(y: np.ndarray, B: int = 10_000, seed: Optional[int] = None) -> float:
    n = int(y.size)
    if n == 0:
        return float("nan")
    if n == 1:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    return float(y[idx].mean(axis=1).std(ddof=1))


def compute_metrics(
    decisions: List[int],
    bootstrap_seed: Optional[int] = None,
    decisions_ab: Optional[List[int]] = None,
    decisions_ba: Optional[List[int]] = None,
) -> Dict:
    """Summarize pairwise judge decisions (0=A wins, 1=B wins, -1=tie) with SE."""
    n = len(decisions)
    if n == 0:
        return {"n": 0, "coverage": 0.0}

    ties = sum(d == -1 for d in decisions)
    wins_a = sum(d == 0 for d in decisions)
    wins_b = sum(d == 1 for d in decisions)
    n_eff = wins_a + wins_b
    coverage = 1.0 - (ties / n)
    winrate_inc_ties = 100.0 * (wins_a + 0.5 * ties) / n

    breakdown = {}
    if decisions_ab is not None and decisions_ba is not None and len(decisions_ab) == n:
        outcomes = summarize_symmetric_outcomes(decisions_ab, decisions_ba)
        breakdown = {
            "true_ties": outcomes["true_ties"],
            "order_conflicts": outcomes["order_conflicts"],
            "conflict_rate": float(outcomes["order_conflicts"] / n),
        }

    if n_eff == 0:
        return {
            "n": n, "wins_a": 0, "wins_b": 0, "ties": ties,
            "coverage": coverage, "winrate_a": float("nan"),
            "winrate_a_including_ties": float(winrate_inc_ties),
            "se": float("nan"), "n_effective": 0, **breakdown,
        }

    p_hat = wins_a / n_eff
    se_analytic = float(np.sqrt(p_hat * (1.0 - p_hat) / n_eff) * 100.0) if n_eff > 1 else 0.0
    non_tie = np.array([1 if d == 0 else 0 for d in decisions if d != -1], dtype=np.int8)
    se_boot = float(bootstrap_prop_se(non_tie, seed=bootstrap_seed) * 100.0)

    return {
        "n": n,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "coverage": float(coverage),
        "winrate_a": float(p_hat * 100.0),
        "winrate_a_including_ties": float(winrate_inc_ties),
        "se": se_analytic,
        "se_bootstrap": se_boot,
        "n_effective": n_eff,
        **breakdown,
    }
