"""JSONL recording and experiment summary persistence helpers."""

import json
import os
from typing import Dict


def append_jsonl(path: str, record: Dict) -> None:
    """Append one JSON record immediately so progress survives interruption."""
    with open(path, "a", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, allow_nan=True)
        f.write("\n")
        f.flush()


def save_summary(args, config, train_ds, eval_ds) -> None:
    """Save resolved run configuration and dataset stats to ``summary.json``."""
    context_n = train_ds[0].get("context_n") if len(train_ds) else None
    summary = {
        **vars(args),
        "train_n": len(train_ds),
        "eval_n": len(eval_ds),
        "context_n": context_n,
        "lora_r": config.lora_r,
        "distillation_topk": config.distillation_topk,
    }

    out_path = os.path.join(args.eval_dir, "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Summary saved: {out_path}", flush=True)
