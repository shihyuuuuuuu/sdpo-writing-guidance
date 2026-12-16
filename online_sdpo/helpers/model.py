"""Model loading and batched HuggingFace chat generation helpers."""

from typing import Dict, List, Optional

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
)


def load_model_and_tokenizer(model_name: str, gpu: str, attn: str = "sdpa"):
    """Load a 4-bit NF4 quantized CausalLM and left-padded tokenizer on ``cuda:<gpu>``."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    config = AutoConfig.from_pretrained(model_name)
    if "text_config" in getattr(config, "sub_configs", {}) and hasattr(config, "get_text_config"):
        config = config.get_text_config()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        config=config,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        attn_implementation=attn,
        device_map={"": f"cuda:{gpu}"},
    )
    tok = AutoTokenizer.from_pretrained(
        model_name, use_fast=True, padding_side="left", truncation_side="left",
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


@torch.no_grad()
def generate_chat_batch(
    model,
    tokenizer,
    device,
    chats: List[List[Dict[str, str]]],
    max_input_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float = 0.8,
    repetition_penalty: float = 1.0,
    batch_size: Optional[int] = None,
) -> List[str]:
    """Generate chat completions, optionally chunked into ``batch_size`` mini-batches."""
    if not chats:
        return []
    if batch_size is not None and len(chats) > batch_size:
        outputs: List[str] = []
        for start in range(0, len(chats), batch_size):
            outputs.extend(
                generate_chat_batch(
                    model,
                    tokenizer,
                    device,
                    chats[start:start + batch_size],
                    max_input_tokens=max_input_tokens,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )
            )
        return outputs

    prompt_texts = [
        tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for chat in chats
    ]
    enc = tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
        add_special_tokens=False,
    ).to(device)

    prompt_len = enc["input_ids"].shape[-1]
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "use_cache": True,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if repetition_penalty and repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty
    if temperature > 0:
        gen_kwargs.update(temperature=temperature, top_p=top_p)

    output_ids = model.generate(**enc, generation_config=GenerationConfig(**gen_kwargs))
    generated_ids = output_ids[:, prompt_len:]
    return [
        text.strip()
        for text in tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    ]
