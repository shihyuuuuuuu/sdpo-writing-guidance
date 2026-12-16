"""
Core SDPO update logic for live, single-user chat training.

Owns the model, tokenizer, optimizer, and handles both
generation (eval mode) and per-turn gradient updates (train mode).
"""
import json
import os
import time
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file, save_file
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)

from .helpers.loss import (
    full_distillation_loss,
    jsd_loss,
    opsd_forward_kl_clip_loss,
    sft_ce_loss,
    simple_signal_loss,
)
from .helpers.model import generate_chat_batch, load_model_and_tokenizer
from .online_sdpo_updater_config import OnlineSDPOConfig
from prompts.writer import build_writer_teacher_messages


class OnlineSDPOUpdater:

    def __init__(self, config: OnlineSDPOConfig):
        self.config = config
        self.step = 0

        # vLLM state
        self.llm = None  # vLLM LLM instance
        self._latest_lora_path: Optional[str] = None
        self._lora_request_id: int = 0
        self._vllm_lora_disabled: bool = False
        self._vllm_uses_language_model_prefix: bool = False
        self._has_teacher_adapter: bool = False

        print("[LIVE SDPO] Loading model and tokenizer...", flush=True)
        self._load_model_and_tokenizer()
        print("[LIVE SDPO] Setting up optimizer...", flush=True)
        self._setup_optimizer()
        print("[LIVE SDPO] Updater ready.", flush=True)

    # ------------------------------------------------------------------ #
    #  Initialization
    # ------------------------------------------------------------------ #

    def _load_model_and_tokenizer(self):
        self.model, self.tokenizer = load_model_and_tokenizer(
            self.config.model, self.config.model_gpu, self.config.attn_implementation
        )

        if self.config.use_lora:
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
            self.model.config.use_cache = False

            init_adapter = (self.config.init_adapter or "").strip()
            teacher_adapter = (self.config.teacher_adapter or "").strip()

            if init_adapter:
                if not os.path.isdir(init_adapter):
                    raise FileNotFoundError(f"init_adapter directory not found: {init_adapter}")
                print(f"[LIVE SDPO] Initializing student LoRA ('default') from {init_adapter}", flush=True)
                self.model = PeftModel.from_pretrained(
                    self.model,
                    init_adapter,
                    adapter_name="default",
                    is_trainable=True,
                )
            else:
                lora_cfg = LoraConfig(
                    r=self.config.lora_r,
                    lora_alpha=self.config.lora_alpha,
                    target_modules=self.config.lora_target_modules,
                    lora_dropout=self.config.lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.model = get_peft_model(self.model, lora_cfg)

            if teacher_adapter and self.config.fixed_teacher:
                if not os.path.isdir(teacher_adapter):
                    raise FileNotFoundError(f"teacher_adapter directory not found: {teacher_adapter}")
                print(f"[LIVE SDPO] Loading frozen teacher LoRA ('teacher') from {teacher_adapter}", flush=True)
                self.model.load_adapter(
                    teacher_adapter,
                    adapter_name="teacher",
                    is_trainable=False,
                )
                self.model.set_adapter("default")
                self._has_teacher_adapter = True

            self.model.print_trainable_parameters()

        self.device = next(self.model.parameters()).device
        print(f"[LIVE SDPO] Training model loaded on {self.device}", flush=True)

        # vLLM inference engine
        if self.config.model_vllm:
            self._init_vllm()

    def _setup_optimizer(self):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            eps=self.config.adam_epsilon,
        )

        max_decay_steps = max(1, int(self.config.max_decay_steps))
        warmup_steps = min(max(0, int(self.config.warmup_steps)), max(0, max_decay_steps - 1))
        decay_steps = max(1, max_decay_steps - warmup_steps)
        min_lr = self.config.learning_rate * self.config.min_lr_ratio

        if self.config.scheduler_type == "linear":
            decay_scheduler = LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=self.config.min_lr_ratio,
                total_iters=decay_steps,
            )
        else:
            decay_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=decay_steps,
                eta_min=min_lr,
            )

        if warmup_steps > 0:
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=1.0 / (warmup_steps + 1),
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, decay_scheduler],
                milestones=[warmup_steps],
            )
        else:
            self.scheduler = decay_scheduler

    # ------------------------------------------------------------------ #
    #  vLLM initialization
    # ------------------------------------------------------------------ #

    def _init_vllm(self):
        vllm_gpu = str(self.config.vllm_gpu)
        original_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")

        print(f"[LIVE SDPO] Initializing vLLM on GPU {vllm_gpu}...", flush=True)
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = vllm_gpu

            from vllm import LLM

            self.llm = LLM(
                model=self.config.model,
                # Quantize the original checkpoint in-flight for vLLM
                # inference. This keeps the vLLM copy consistent with the
                # QLoRA training setup without requiring a separate
                # pre-quantized checkpoint.
                quantization="bitsandbytes",
                load_format="bitsandbytes",
                dtype="bfloat16",
                max_model_len=max(4096, self.config.max_input_tokens + self.config.max_new_tokens),
                tensor_parallel_size=1,
                gpu_memory_utilization=self.config.vllm_gpu_mem,
                enable_lora=True,
                max_lora_rank=self.config.lora_r,
                language_model_only=True,
            )
            hf_cfg = getattr(
                getattr(getattr(self.llm, "llm_engine", None), "model_config", None),
                "hf_config",
                None,
            )
            archs = getattr(hf_cfg, "architectures", None) or []
            self._vllm_uses_language_model_prefix = hasattr(hf_cfg, "vision_config") or any(
                "ConditionalGeneration" in str(a) for a in archs
            )
        finally:
            if original_visible_devices is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = original_visible_devices

        print(
            f"[LIVE SDPO] vLLM ready on GPU {vllm_gpu}; "
            f"CUDA_VISIBLE_DEVICES restored to {original_visible_devices!r}.",
            flush=True,
        )

    def generate_responses_batch(
        self,
        messages_list: List[List[Dict[str, str]]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> List[str]:
        """Generate responses for multiple prompts in a single batched call.
        """
        if self.config.model_vllm:
            return self._generate_vllm_batch(messages_list, max_new_tokens, temperature)

        return self._generate_hf_batch(messages_list, max_new_tokens, temperature)

    def _generate_hf_batch(
        self,
        messages_list: List[List[Dict[str, str]]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> List[str]:
        """Generate completions for multiple prompts on one HF model/device."""
        self._enter_inference_mode()
        effective_temp = temperature if temperature is not None else self.config.temperature
        return generate_chat_batch(
            self.model,
            self.tokenizer,
            self.device,
            messages_list,
            self.config.max_input_tokens,
            max_new_tokens or self.config.max_new_tokens,
            effective_temp,
            self.config.top_p,
            repetition_penalty=1.0,
        )

    def _generate_vllm_batch(
        self,
        messages_list: List[List[Dict[str, str]]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> List[str]:
        """Batched generation using vLLM — all prompts in one call."""
        from vllm import SamplingParams

        prompt_texts = [
            self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for msgs in messages_list
        ]
        encoded = self.tokenizer(
            prompt_texts, add_special_tokens=False, truncation=False,
        )["input_ids"]
        truncated_texts = [
            self.tokenizer.decode(ids[-self.config.max_input_tokens :], skip_special_tokens=False)
            if len(ids) > self.config.max_input_tokens
            else text
            for text, ids in zip(prompt_texts, encoded)
        ]

        effective_temp = temperature if temperature is not None else self.config.temperature
        sampling_params = SamplingParams(
            temperature=effective_temp,
            top_p=self.config.top_p if effective_temp > 0 else 1.0,
            max_tokens=max_new_tokens if max_new_tokens is not None else self.config.max_new_tokens,
        )

        outputs = self.llm.generate(
            truncated_texts,
            sampling_params=sampling_params,
            lora_request=self._get_vllm_lora_request(),
        )
        return [out.outputs[0].text.strip() for out in outputs]
    
    def _get_vllm_lora_request(self):
        if self._vllm_lora_disabled:
            return None
        from vllm.lora.request import LoRARequest
        if self._latest_lora_path is not None:
            return LoRARequest(
                f"live_adapter_{self._lora_request_id}",
                self._lora_request_id,
                self._latest_lora_path,
            )
        return None

    # ------------------------------------------------------------------ #
    #  Generation (inference mode)
    # ------------------------------------------------------------------ #

    def _enter_inference_mode(self):
        self.model.eval()
        self.model.config.use_cache = True

    def _enter_training_mode(self):
        self.model.train()
        self.model.config.use_cache = False

    @contextmanager
    def base_model_context(self):
        """Temporarily disable all LoRA adapters to expose the untouched base policy."""
        was_training = self.model.training
        was_vllm_lora_disabled = self._vllm_lora_disabled
        self.model.eval()
        self._vllm_lora_disabled = True
        ctx = self.model.disable_adapter() if self.config.use_lora else nullcontext()
        try:
            with ctx:
                yield
        finally:
            self._vllm_lora_disabled = was_vllm_lora_disabled
            if self.config.use_lora and self._has_teacher_adapter:
                self.model.set_adapter("default")
            self.model.train(was_training)

    @contextmanager
    def teacher_context(self):
        """Evaluate the teacher with frozen SFT adapter (when present) or base policy."""
        was_training = self.model.training
        self.model.eval()
        if self.config.fixed_teacher and self.config.use_lora:
            if self._has_teacher_adapter:
                self.model.set_adapter("teacher")
                try:
                    yield
                finally:
                    self.model.set_adapter("default")
                    self.model.train(was_training)
                return
            adapter_context = self.model.disable_adapter()
        else:
            adapter_context = nullcontext()
        try:
            with adapter_context:
                yield
        finally:
            self.model.train(was_training)

    # ------------------------------------------------------------------ #
    #  Training step
    # ------------------------------------------------------------------ #

    @contextmanager
    def training_mode(self):
        """Enter training mode and restore inference mode on exit."""
        self._enter_training_mode()
        try:
            yield
        finally:
            self._enter_inference_mode()

    def optimizer_step(self) -> Tuple[float, float]:
        """Clip gradients, step optimizer and LR scheduler, and return ``(grad_norm, lr)``."""
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            self.config.max_grad_norm,
        )
        learning_rate = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        if self.scheduler.last_epoch < self.config.max_decay_steps:
            self.scheduler.step()
        return float(grad_norm.item()), float(learning_rate)

    def _prepare_interactions(
        self, interactions: List[Dict[str, Any]],
    ) -> List[Tuple[str, str, torch.Tensor]]:
        """Render student/teacher chat templates and tokenize completion targets."""
        prepared: List[Tuple[str, str, torch.Tensor]] = []
        is_sft = self.config.loss_mode == "sft"
        eos = self.tokenizer.eos_token or ""
        for interaction in interactions:
            messages = interaction["messages_before_response"]
            raw_target = (
                interaction["p_next"] if is_sft else interaction["assistant_response"]
            )
            completion_ids = self.tokenizer(
                [raw_target.rstrip() + eos],
                add_special_tokens=False,
                return_tensors="pt",
            )["input_ids"]

            x_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if is_sft:
                xo_text = ""
            else:
                xo_messages = build_writer_teacher_messages(
                    messages,
                    reference=interaction.get("p_next", ""),
                    language=self.config.language,
                    teacher_mode=self.config.teacher_mode,
                    exemplars=interaction.get("exemplars", ""),
                    critique=interaction.get("critique", ""),
                )
                xo_text = self.tokenizer.apply_chat_template(
                    xo_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            prepared.append((x_text, xo_text, completion_ids))
        return prepared

    def _compute_example_loss(
        self, x_text: str, xo_text: str, completion_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Dispatch the configured loss function for one interaction."""
        mode = self.config.loss_mode
        if mode == "sft":
            return sft_ce_loss(self, x_text, completion_ids)
        if mode == "simple_signal":
            return simple_signal_loss(
                self, x_text, xo_text, completion_ids, self.config.signal_clip,
            )
        if mode == "full_distillation":
            return full_distillation_loss(self, x_text, xo_text, completion_ids)
        if mode == "opsd_forward_kl_clip":
            return opsd_forward_kl_clip_loss(self, x_text, xo_text, completion_ids)
        if mode == "jsd":
            return jsd_loss(self, x_text, xo_text, completion_ids)
        raise ValueError(f"Unknown loss_mode: {mode}")

    def _aggregate_batch_metrics(
        self,
        batch_metrics: List[Dict[str, Any]],
        losses: List[float],
        grad_norm: float,
        learning_rate: float,
        train_time_s: float,
    ) -> Dict[str, Any]:
        batch_size = len(batch_metrics)
        metrics: Dict[str, Any] = {}
        for key in batch_metrics[0]:
            if key == "token_debug":
                continue
            values = [ex[key] for ex in batch_metrics]
            if key == "completion_tokens":
                metrics[key] = sum(values)
            elif all(isinstance(v, (int, float)) for v in values):
                metrics[key] = sum(values) / batch_size
            else:
                metrics[key] = values[0]

        if "token_debug" in batch_metrics[0]:
            metrics["token_debug"] = [ex["token_debug"] for ex in batch_metrics]

        metrics.update(
            step=self.step,
            grad_norm=grad_norm,
            learning_rate=learning_rate,
            loss=sum(losses) / batch_size,
            batch_size=batch_size,
            train_steps_per_batch=self.config.train_steps_per_batch,
            train_time_s=round(train_time_s, 2),
        )
        return metrics

    def _save_student_weights(self, output_dir: str) -> None:
        """Save only the live student adapter (excluding any frozen teacher adapter)."""
        os.makedirs(output_dir, exist_ok=True)
        if self._has_teacher_adapter:
            self.model.save_pretrained(output_dir, selected_adapters=["default"])
        else:
            self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    @staticmethod
    def _remap_adapter_for_vllm_vl(adapter_dir: str) -> None:
        """Remap CausalLM LoRA keys to vLLM's ``language_model`` multimodal wrapper."""
        weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
        if not os.path.isfile(weights_path):
            return
        state_dict = load_file(weights_path)
        remapped = {}
        changed = False
        for key, value in state_dict.items():
            if key.startswith("base_model.model.model.layers."):
                new_key = key.replace(
                    "base_model.model.model.layers.",
                    "base_model.model.model.language_model.layers.",
                    1,
                )
                remapped[new_key] = value
                changed = True
            else:
                remapped[key] = value
        if changed:
            save_file(remapped, weights_path)

    def _sync_vllm_adapter(self) -> None:
        adapter_path = self.config.live_adapter_dir
        self._save_student_weights(adapter_path)
        if self._vllm_uses_language_model_prefix:
            self._remap_adapter_for_vllm_vl(adapter_path)
        self._latest_lora_path = adapter_path
        self._lora_request_id += 1

    def train_batch(self, interactions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Update once from the mean gradient of an interaction batch."""
        if not interactions:
            raise ValueError("train_batch requires at least one interaction")

        t0 = time.time()
        with self.training_mode():
            prepared = self._prepare_interactions(interactions)
            batch_size = len(prepared)
            for _ in range(self.config.train_steps_per_batch):
                self.optimizer.zero_grad(set_to_none=True)
                losses: List[float] = []
                batch_metrics: List[Dict[str, Any]] = []
                for x_text, xo_text, completion_ids in prepared:
                    loss, ex_metrics = self._compute_example_loss(
                        x_text, xo_text, completion_ids,
                    )
                    (loss / batch_size).backward()
                    losses.append(loss.detach().item())
                    batch_metrics.append(ex_metrics)
                grad_norm, learning_rate = self.optimizer_step()

            self.step += 1
            metrics = self._aggregate_batch_metrics(
                batch_metrics, losses, grad_norm, learning_rate, time.time() - t0,
            )

            if self.config.model_vllm:
                self._sync_vllm_adapter()

        return metrics

    # ------------------------------------------------------------------ #
    #  Checkpointing
    # ------------------------------------------------------------------ #

    def save_adapter(self, output_dir: str) -> None:
        """Save the live LoRA adapter for reload-parity evaluation."""
        if not self.config.use_lora:
            raise ValueError("save_adapter requires config.use_lora=True")
        self._save_student_weights(output_dir)
        with open(os.path.join(output_dir, "adapter_metadata.json"), "w", encoding="utf-8") as f:
            json.dump({
                "format_version": 1,
                "base_model": self.config.model,
                "use_lora": True,
                "lora_r": self.config.lora_r,
                "lora_alpha": self.config.lora_alpha,
                "lora_target_modules": self.config.lora_target_modules,
            }, f, ensure_ascii=False, indent=2)
            f.write("\n")

    def load_adapter(self, adapter_dir: str) -> None:
        """Load saved LoRA adapter weights into the live PEFT model."""
        if not self.config.use_lora:
            raise ValueError("load_adapter requires config.use_lora=True")
        weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Missing LoRA weights: {weights_path}")
        state_dict = load_file(weights_path, device=str(self.device))
        set_peft_model_state_dict(self.model, state_dict, adapter_name="default")
        if self._has_teacher_adapter:
            self.model.set_adapter("default")
        if self.config.model_vllm:
            self._sync_vllm_adapter()
        print(f"[LIVE SDPO] Loaded LoRA adapter ← {adapter_dir}", flush=True)
