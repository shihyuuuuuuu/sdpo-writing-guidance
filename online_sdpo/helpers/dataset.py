"""Dataset loading and preparation helpers for online SDPO evaluation."""

from dataclasses import dataclass
import os
import random
from typing import Optional, cast

from datasets import Dataset as HFDataset, DatasetDict, load_dataset

from prompts.writer import get_author_rule


class RandomAuthorContextSampler:
    """Sample fixed-length token spans from a dataset split's author text."""

    def __init__(self, train_ds, tokenizer, tokens: int, seed: int):
        if tokens <= 0:
            raise ValueError(f"tokens must be positive, got {tokens}")
        seen_paragraphs = set()
        texts = []
        for example in train_ds:
            for key in ("p_context", "p_next"):
                raw = str(example.get(key, "")).strip()
                if not raw:
                    continue
                for para in raw.split("\n\n"):
                    para = para.strip()
                    if para and para not in seen_paragraphs:
                        seen_paragraphs.add(para)
                        texts.append(para)
        if not texts:
            raise ValueError("Training data has no p_context/p_next text to sample")

        self.tokenizer = tokenizer
        self.tokens = int(tokens)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.token_ids = tokenizer.encode("\n\n".join(texts), add_special_tokens=False)
        if len(self.token_ids) < self.tokens:
            raise ValueError(
                f"Training corpus has only {len(self.token_ids)} tokens, "
                f"cannot sample {self.tokens} tokens"
            )

    def sample(self) -> str:
        start = self.rng.randint(0, len(self.token_ids) - self.tokens)
        return self.tokenizer.decode(
            self.token_ids[start:start + self.tokens],
            skip_special_tokens=True,
        )

    def sample_non_overlapping(self, *forbidden_texts: str, max_tries: int = 12) -> str:
        """Sample an author span that avoids overlapping with current context/target paragraphs."""
        anchors = [
            para.strip()[:32]
            for t in forbidden_texts
            if isinstance(t, str)
            for para in t.split("\n\n")
            if len(para.strip()) >= 12
        ]
        candidate = ""
        for _ in range(max_tries):
            candidate = self.sample()
            if not any(anchor in candidate for anchor in anchors):
                return candidate
        return candidate


@dataclass
class Dataset:
    """Container for loaded dataset splits and resolved author metadata."""

    full_train_ds: HFDataset
    train_ds: HFDataset
    eval_ds: HFDataset
    test_ds: Optional[HFDataset]
    author: str
    author_rule: str


def prepare_ds(ds: HFDataset, seed: int, n: int) -> HFDataset:
    """Shuffle a dataset split deterministically and select up to ``n`` examples."""
    return ds.shuffle(seed=seed).select(range(min(n, len(ds))))


def load_datasets(args) -> Dataset:
    """Load train/validation/test JSONL splits and resolve author writing rules."""
    data_files = {"train": args.train_jsonl, "validation": args.val_jsonl}
    has_test = bool(args.test_jsonl and os.path.isfile(args.test_jsonl))
    if has_test:
        data_files["test"] = args.test_jsonl

    dsd = cast(DatasetDict, load_dataset("json", data_files=data_files))
    full_train_ds = dsd["train"]
    train_ds = prepare_ds(full_train_ds, args.seed, args.train_n)
    eval_ds = prepare_ds(dsd["validation"], args.seed, args.eval_n)
    test_ds = prepare_ds(dsd["test"], args.seed, args.eval_n) if has_test else None
    author = (
        (train_ds[0].get("metadata") or {}).get("author", "unknown")
        if len(train_ds)
        else "unknown"
    )

    # Resolve optional writer-level author rule (shared by Base, Student, and Teacher)
    author_rule = get_author_rule(author=author) if args.use_author_rule else ""
    if author_rule:
        print(f"[EVAL] Author rule enabled in writer prompt: AUTHOR_RULES[{author}]", flush=True)
    elif args.use_author_rule:
        print(
            f"[EVAL] --use_author_rule is enabled, but no entry exists in AUTHOR_RULES for author={author!r}",
            flush=True,
        )
    else:
        print(f"[EVAL] Author rule disabled (author={author!r})", flush=True)

    return Dataset(
        full_train_ds=full_train_ds,
        train_ds=train_ds,
        eval_ds=eval_ds,
        test_ds=test_ds,
        author=author,
        author_rule=author_rule,
    )
