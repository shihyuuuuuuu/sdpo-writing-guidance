"""Configuration dataclass and validation for OnlineSDPOUpdater."""

from dataclasses import dataclass, field, fields
import os
from typing import Optional

_VALID_LOSS_MODES = frozenset({
    "sft",
    "simple_signal",
    "full_distillation",
    "opsd_forward_kl_clip",
    "jsd",
})
_VALID_TEACHER_MODES = frozenset({
    "p_next",
    "exemplar",
    "critique",
    "exemplar_critique",
})


@dataclass(kw_only=True)
class OnlineSDPOConfig:
    """Configuration for OnlineSDPOUpdater.

    Fields without a ``[internal]`` or ``[<loss_mode> only]`` note are
    typically populated from CLI / ``.env`` via :meth:`from_args`.
    """

    # ── Model & Paths ──
    model: str = "Qwen/Qwen3.5-9B"
    checkpoint_dir: str = ""
    live_adapter_dir: Optional[str] = None
    save_best_checkpt: bool = True
    attn_implementation: str = "sdpa"  # [internal]

    # ── Training & Optimizer ──
    batch_size: int = 16
    learning_rate: float = 2e-6
    max_decay_steps: int = 32
    scheduler_type: str = "cosine"  # "linear" | "cosine"
    warmup_steps: int = 5
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 0.3
    train_steps_per_batch: int = 1  # [internal] K optimizer updates per batch
    adam_epsilon: float = 1e-6      # [internal]
    weight_decay: float = 0.0       # [internal]

    # ── Generation ──
    max_input_tokens: int = 2048
    max_new_tokens: int = 1024
    temperature: float = 0.7
    language: str = "zh"
    top_p: float = 0.8              # [internal]

    # ── SDPO Teacher & Loss ──
    loss_mode: str = "full_distillation"
    teacher_mode: str = "p_next"
    teacher_exemplar_tokens: int = 1600
    fixed_teacher: bool = True          # [internal] freeze initial policy as teacher
    ignore_first_k: int = 0             # [internal]
    jsd_beta: float = 0.5               # [jsd only]
    signal_clip: float = 1.0            # [simple_signal only] 0 = no clipping
    pointwise_clip: float = 0.05        # [opsd_forward_kl_clip only]
    distillation_topk: int = 20         # [full_distillation only]
    distillation_add_tail: bool = True  # [full_distillation only]

    # ── LoRA ──
    use_lora: bool = True               # [internal]
    init_adapter: str = ""              # [internal]
    teacher_adapter: str = ""           # [internal]
    lora_r: int = 64                    # [internal]
    lora_alpha: int = 128               # [internal]
    lora_dropout: float = 0.0           # [internal]
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )                                   # [internal]

    # ── Runtime / GPU / vLLM ──
    model_gpu: str = "0"
    model_vllm: bool = False
    vllm_gpu: str = "1"
    vllm_gpu_mem: float = 0.5

    def __post_init__(self) -> None:
        self.model_gpu = str(self.model_gpu)
        self.vllm_gpu = str(self.vllm_gpu)
        if self.loss_mode not in _VALID_LOSS_MODES:
            raise ValueError(
                f"Invalid loss_mode={self.loss_mode!r}; expected one of {sorted(_VALID_LOSS_MODES)}"
            )
        if self.teacher_mode not in _VALID_TEACHER_MODES:
            raise ValueError(
                f"Invalid teacher_mode={self.teacher_mode!r}; expected one of {sorted(_VALID_TEACHER_MODES)}"
            )
        if self.loss_mode == "jsd" and not (0.0 <= float(self.jsd_beta) <= 1.0):
            raise ValueError(f"jsd_beta must be in [0, 1] for jsd loss, got {self.jsd_beta}")
        if self.model_vllm and not self.use_lora:
            print("[LIVE SDPO] model_vllm=True forces use_lora=True", flush=True)
            self.use_lora = True

    @classmethod
    def from_args(cls, args) -> "OnlineSDPOConfig":
        """Build an OnlineSDPOConfig from parsed CLI arguments."""
        args_dict = vars(args)
        field_names = {f.name for f in fields(cls)}
        overrides = {
            "learning_rate": args.lr,
            "checkpoint_dir": os.path.join(args.checkpt_dir, "checkpoints"),
            "live_adapter_dir": os.path.join(args.eval_dir, "live_adapter"),
        }
        matched = {
            k: v
            for k, v in args_dict.items()
            if k in field_names and k not in overrides
        }
        return cls(**matched, **overrides)
