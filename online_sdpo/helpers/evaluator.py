import json
import os
import random
import shutil
import tempfile
import time
from functools import cached_property
from typing import Dict, List, Optional

import numpy as np
import torch
from transformers import GenerationConfig
from tqdm import tqdm

from .logging import print_eval_result, print_first_judge
from .record import append_jsonl
from ..online_sdpo_updater import OnlineSDPOUpdater
from prompts.prompt import build_phase1_judge_messages, build_phase1_messages


class RandomAuthorContextSampler:
    """Sample fixed-length token spans from the selected training examples."""

    def __init__(self, train_ds, tokenizer, tokens: int, seed: int):
        if tokens <= 0:
            raise ValueError(f"tokens must be positive, got {tokens}")
        texts = []
        for example in train_ds:
            for key in ("p_context", "p_next"):
                value = str(example.get(key, "")).strip()
                if value:
                    texts.append(value)
        if not texts:
            raise ValueError("Training data has no p_context/p_next text to sample")

        self.tokenizer = tokenizer
        self.tokens = int(tokens)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.token_ids = tokenizer.encode(
            "\n\n".join(texts), add_special_tokens=False
        )
        if len(self.token_ids) < self.tokens:
            raise ValueError(
                f"Training corpus has only {len(self.token_ids)} tokens, "
                f"cannot sample {self.tokens} tokens"
            )

    def sample(self) -> str:
        max_start = len(self.token_ids) - self.tokens
        start = self.rng.randint(0, max_start)
        return self.tokenizer.decode(
            self.token_ids[start:start + self.tokens],
            skip_special_tokens=True,
        )


class Evaluator:
    p_contexts: List[str]
    p_nexts: List[str]
    chats: List[List[Dict[str, str]]]
    
    max_new_tokens: int
    temperature: float
    eval_dir: str

    def __init__(
        self,
        eval_ds,
        lang: str,
        max_new_tokens: int,
        temperature: float,
        eval_dir: str,
        best_checkpoint_dir: str,
        author_context_sampler: Optional[RandomAuthorContextSampler] = None,
    ):
        self.p_contexts = [ex["p_context"].strip() for ex in eval_ds]
        self.p_nexts = [ex["p_next"].strip() for ex in eval_ds]
        self.chats = [build_phase1_messages(c, lang) for c in self.p_contexts]
        self._base_completions = []
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.eval_dir = eval_dir
        self.best_checkpoint_dir = best_checkpoint_dir
        self.author_context_sampler = author_context_sampler
        self.last_author_works: List[str] = []
        self._best_score = self._load_best_score()

    def set_author_context_sampler(self, sampler: Optional[RandomAuthorContextSampler]):
        self.author_context_sampler = sampler

    def _load_best_score(self) -> Optional[float]:
        selection_path = os.path.join(self.best_checkpoint_dir, "selection.json")
        if not os.path.isfile(selection_path):
            return None
        with open(selection_path, encoding="utf-8") as f:
            selection = json.load(f)
        return float(selection.get("score"))

    @staticmethod
    def _selection_score(eval_metrics: Dict) -> Optional[float]:
        n = eval_metrics.get("n", 0)
        if not isinstance(n, int) or n <= 0:
            return None
        return (eval_metrics["wins_a"] - eval_metrics["wins_b"]) / n

    def _save_best_checkpoint(
        self,
        eval_metrics: Dict,
        updater: OnlineSDPOUpdater,
        seed: int,
    ) -> bool:
        score = self._selection_score(eval_metrics)
        if score is None or (
            self._best_score is not None and score <= self._best_score
        ):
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
        os.makedirs(os.path.dirname(self.best_checkpoint_dir), exist_ok=True)
        staging_dir = tempfile.mkdtemp(
            prefix=".best_phase1-", dir=os.path.dirname(self.best_checkpoint_dir),
        )
        try:
            updater.save_merged_model(staging_dir)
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

    @property
    def base_completions(self) -> List[str]:
        return self._base_completions
    
    @base_completions.setter
    def base_completions(self, new_value):
        self._base_completions = new_value
        self.__dict__.pop("baseline_avg_len", None)

    @cached_property
    def baseline_avg_len(self):
        return sum(len(c) for c in self._base_completions) / max(len(self._base_completions), 1)

    # BATCH
    def generate_completions(self, updater: OnlineSDPOUpdater, batch_size=32) -> List[str]:
        """Generate completions for all eval prompts using the current model."""
        completions = []

        for start in range(0, len(self.chats), batch_size):
            batch = self.chats[start:start + batch_size]
            completions.extend(
                updater.generate_responses_batch(
                    batch,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                )
            )

        return completions

    @staticmethod
    def _avg_completion_tokens(completions: List[str], tokenizer) -> float:
        if not completions:
            return 0.0
        encoded = tokenizer(
            completions,
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )["input_ids"]
        return sum(len(ids) for ids in encoded) / len(encoded)

    # 評估這個 updater (和 baseline 比較)
    def evaluate(
        self,
        step: int,
        interactions_seen: int,
        updater: OnlineSDPOUpdater,
        seed,
        judge,
    ):
        # 先檢查是否有 baseline completions
        eval_metrics_path = os.path.join(self.eval_dir, "eval_metrics.jsonl")
        eval_completions_path = os.path.join(self.eval_dir, "eval_completions.jsonl")

        if updater.config.model_vllm:
            self._check_vllm_adapter(step, updater)

        torch.cuda.empty_cache()
        print(f"\n[EVAL @ step {step}] Generating eval completions...", flush=True)
        t_eval = time.time()
        current_completions = self.generate_completions(updater)
        eval_gen_time = time.time() - t_eval
        current_avg_len = sum(len(c) for c in current_completions) / max(len(current_completions), 1)
        current_avg_tokens = self._avg_completion_tokens(
            current_completions, updater.tokenizer,
        )
        baseline_avg_tokens = self._avg_completion_tokens(
            self.base_completions, updater.tokenizer,
        )
        print(f"[EVAL @ step {step}] avg_len={current_avg_len:.0f} chars (baseline={self.baseline_avg_len:.0f})", flush=True)
        
        print(f"[EVAL @ step {step}] Running judge ({len(self.p_contexts)} comparisons)...", flush=True)
        t_judge = time.time()
        eval_metrics = self._run_evaluation(
            judge, current_completions, bootstrap_seed=seed,
            progress_desc=f"Judge step {step}",
        )
        judge_time = time.time() - t_judge

        eval_metrics["step"] = step
        eval_metrics["interactions_seen"] = interactions_seen
        eval_metrics["eval_gen_time_s"] = round(eval_gen_time, 1)
        eval_metrics["judge_time_s"] = round(judge_time, 1)
        eval_metrics["current_avg_tokens"] = round(current_avg_tokens, 2)
        eval_metrics["baseline_avg_tokens"] = round(baseline_avg_tokens, 2)
        if self.author_context_sampler is not None:
            eval_metrics["judge_author_context_tokens"] = self.author_context_sampler.tokens
            eval_metrics["judge_author_context_seed"] = self.author_context_sampler.seed
            eval_metrics["judge_author_context_source"] = "train_split"
        if step == 1:
            messages = build_phase1_judge_messages(
                self.p_contexts[0], self.p_nexts[0], current_completions[0],
                self.base_completions[0], author=judge.author, language=judge.language,
                author_works=(self.last_author_works[0] if self.last_author_works else ""),
            )
            decisions = eval_metrics.get("decisions", [])
            print_first_judge(messages, decisions, judge)
        
        append_jsonl(eval_metrics_path, eval_metrics)
        print_eval_result(eval_metrics, eval_gen_time, judge_time)
        if updater.config.save_best_checkpoint:
            self._save_best_checkpoint(eval_metrics, updater, seed)
        eval_completion_record = self._get_eval_record(
            eval_metrics, judge, current_completions,
        )
        append_jsonl(eval_completions_path, eval_completion_record)

    def _check_vllm_adapter(self, step: int, updater: OnlineSDPOUpdater):
        adapter_path = updater._latest_lora_path
        request_id = updater._lora_request_id
        print(
            f"[EVAL @ step {step}] vLLM LoRA: path={adapter_path!r}, request_id={request_id}",
            flush=True,
        )
        adapter_saved = adapter_path is not None and all(
            os.path.isfile(os.path.join(adapter_path, name))
            for name in ("adapter_config.json", "adapter_model.safetensors")
        )
        if not adapter_saved or request_id != step:
            raise RuntimeError(
                f"[EVAL @ step {step}] vLLM LoRA adapter is missing or stale "
                f"(path={adapter_path!r}, request_id={request_id}). "
                "Refusing to evaluate the base model as current."
            )
        
    def _get_eval_record(self, eval_metrics, judge, current_completions):
        debug_n = min(100, len(self.p_contexts))
        decisions = eval_metrics.get("decisions", [])
        raw_ab = getattr(judge, "last_raw_outputs_ab", [])
        raw_ba = getattr(judge, "last_raw_outputs_ba", [])
        decisions_ab = getattr(judge, "last_decisions_ab", [])
        decisions_ba = getattr(judge, "last_decisions_ba", [])

        eval_completion_record = {
            "step": eval_metrics["step"],
            "completions": [
                {
                    "prompt": p,
                    "current": c,
                    "baseline": b,
                    "judge": {
                        # ab_raw：A=current、B=baseline
                        # ba_raw：A=baseline、B=current
                        # ab_decision / ba_decision：各自解析出的結果
                        # final_decision：
                        # - 0：current 勝
                        # - 1：baseline 勝
                        # - -1：tie 或兩次判定不一致
                        "ab_raw": raw_ab[i] if i < len(raw_ab) else "",
                        "ba_raw": raw_ba[i] if i < len(raw_ba) else "",
                        "ab_decision": decisions_ab[i] if i < len(decisions_ab) else None,
                        "ba_decision": decisions_ba[i] if i < len(decisions_ba) else None,
                        "final_decision": decisions[i] if i < len(decisions) else None,
                    },
                } for i, (p, c, b) in enumerate(
                    zip(self.p_contexts[:debug_n], current_completions[:debug_n], self.base_completions[:debug_n])
                )
            ]
        }

        return eval_completion_record

    def _run_evaluation(
        self,
        judge,
        current_completions: List[str],
        bootstrap_seed: Optional[int] = None,
        progress_desc: Optional[str] = None,
    ) -> Dict:
        """Run pairwise judge comparison, return metrics dict with per-example decisions."""
        self.last_author_works = []
        if self.author_context_sampler is not None:
            self.last_author_works = [
                self.author_context_sampler.sample() for _ in self.p_contexts
            ]
        total_calls = 2 * len(self.p_contexts)
        progress = tqdm(
            total=total_calls,
            desc=progress_desc or "Judging",
            unit="judgement",
            dynamic_ncols=True,
            leave=False,
        )
        try:
            decisions = judge.choose_batch_generated(
                prompts=self.p_contexts,
                references=self.p_nexts,
                completions_a=current_completions,
                completions_b=self.base_completions,
                author_works=self.last_author_works or None,
                progress_callback=progress.update,
            )
        finally:
            progress.close()
        metrics = compute_metrics(decisions, bootstrap_seed=bootstrap_seed)
        metrics["decisions"] = decisions  # per-example: 0=current wins, 1=baseline wins, -1=tie
        return metrics


def _non_tie_outcomes(decisions: List[int]) -> np.ndarray:
    return np.array([1 if d == 0 else 0 for d in decisions if d != -1], dtype=np.int8)


def bootstrap_prop_se(y: np.ndarray, B: int = 10_000, seed: Optional[int] = None) -> float:
    n = int(y.size)
    if n == 0:
        return float("nan")
    if n == 1:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    boot_means = y[idx].mean(axis=1)
    return float(boot_means.std(ddof=1))


def compute_metrics(decisions: List[int], bootstrap_seed: Optional[int] = None) -> Dict:
    n = len(decisions)
    if n == 0:
        return {"n": 0, "coverage": 0.0}

    ties = sum(d == -1 for d in decisions)
    wins_a = sum(d == 0 for d in decisions)
    wins_b = sum(d == 1 for d in decisions)
    n_eff = wins_a + wins_b
    coverage = 1.0 - (ties / n)

    if n_eff == 0:
        return {"n": n, "wins_a": 0, "wins_b": 0, "ties": ties,
                "coverage": coverage, "winrate_a": float("nan"),
                "se": float("nan"), "n_effective": 0}

    p_hat = wins_a / n_eff
    se_analytic = float(np.sqrt(p_hat * (1.0 - p_hat) / n_eff) * 100.0) if n_eff > 1 else 0.0
    se_boot = float(bootstrap_prop_se(_non_tie_outcomes(decisions), seed=bootstrap_seed) * 100.0)

    return {
        "n": n,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "coverage": float(coverage),
        "winrate_a": float(p_hat * 100.0),
        "se": se_analytic,
        "se_bootstrap": se_boot,
        "n_effective": n_eff,
    }
