"""Loss functions and per-token log-probability scoring for Online SDPO."""

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

_TEACHER_CONTEXT_HEADROOM = 2048


def _score_teacher_and_student(
    updater,
    x_text: str,
    xo_text: str,
    completion_ids: torch.Tensor,
    need_logits: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run deterministic no-grad teacher pass and gradient-enabled student pass."""
    with updater.teacher_context():
        with torch.no_grad():
            teacher_logps, _, teacher_logits = _compute_token_logprobs(
                updater, xo_text, completion_ids, need_grad=False, need_logits=need_logits,
            )

    student_logps, mask, student_logits = _compute_token_logprobs(
        updater, x_text, completion_ids, need_grad=True, need_logits=need_logits,
    )
    return teacher_logps, teacher_logits, student_logps, mask, student_logits


def _build_token_debug(
    updater,
    completion_ids: torch.Tensor,
    student_logps: torch.Tensor,
    teacher_logps: torch.Tensor,
    signal: torch.Tensor,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build per-token debug record aligned with ``ignore_first_k`` slicing."""
    full_ids = completion_ids[0].detach().cpu().tolist()
    k = updater.config.ignore_first_k
    token_ids = full_ids[k:] if (k > 0 and len(full_ids) > k) else full_ids
    token_strings = [
        updater.tokenizer.decode(
            [int(tid)], skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        for tid in token_ids
    ]
    record = {
        "token_ids": token_ids,
        "token_text": token_strings,
        "completion_text": updater.tokenizer.decode(
            full_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False,
        ),
        "logp_x": student_logps[0].detach().cpu().tolist(),
        "logp_xo": teacher_logps[0].detach().cpu().tolist(),
        "signal": signal[0].detach().cpu().tolist(),
    }
    if extra:
        record.update(extra)
    return record


def sft_ce_loss(
    updater,
    x_text: str,
    target_ids: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Token-averaged cross-entropy loss on gold continuation tokens (p_next + EOS)."""
    logps_x, mask_x, _ = _compute_token_logprobs(
        updater, x_text, target_ids, need_grad=True, need_logits=False,
    )
    mask_f = mask_x.float()
    total_tokens = mask_f.sum().clamp(min=1.0)
    loss = -(logps_x * mask_f).sum() / total_tokens
    metrics = {
        "sft_nll": loss.detach().item(),
        "policy_logp_mean": (logps_x.detach() * mask_f).sum().item() / total_tokens.item(),
        "completion_tokens": int(total_tokens.item()),
        "loss_mode": "sft",
    }
    return loss, metrics


def simple_signal_loss(
    updater,
    x_text: str,
    xo_text: str,
    completion_ids: torch.Tensor,
    signal_clip: float,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Length-normalized policy-gradient loss: ``-(signal.detach() * log pi(y|x))``."""
    logps_xo, _, logps_x, mask_x, _ = _score_teacher_and_student(
        updater, x_text, xo_text, completion_ids, need_logits=False,
    )

    mask_f = mask_x.float()
    length = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)

    per_token_diff = (logps_xo - logps_x).detach()
    if signal_clip > 0:
        per_token_diff = per_token_diff.clamp(-signal_clip, signal_clip)
    per_token_loss = -(per_token_diff * logps_x) * mask_f
    loss = (per_token_loss.sum(dim=1, keepdim=True) / length).mean()

    total_tokens = mask_f.sum().clamp(min=1.0)
    metrics = {
        "signal_mean": (per_token_diff * mask_f).sum().item() / total_tokens.item(),
        "signal_std": per_token_diff[mask_x.bool()].std().item() if mask_x.any() else 0.0,
        "policy_logp_mean": (logps_x.detach() * mask_f).sum().item() / total_tokens.item(),
        "critic_logp_mean": (logps_xo * mask_f).sum().item() / total_tokens.item(),
        "completion_tokens": int(total_tokens.item()),
        "token_debug": _build_token_debug(
            updater, completion_ids, logps_x, logps_xo, per_token_diff,
        ),
    }
    return loss, metrics


def full_distillation_loss(
    updater,
    x_text: str,
    xo_text: str,
    completion_ids: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Reverse KL top-k distillation: ``KL(student || teacher)`` on student's top-k support."""
    _, logits_xo, logps_x, mask_x, logits_x = _score_teacher_and_student(
        updater, x_text, xo_text, completion_ids, need_logits=True,
    )

    mask_f = mask_x.float()
    total_tokens = mask_f.sum().clamp(min=1.0)
    K = updater.config.distillation_topk

    student_log_probs = F.log_softmax(logits_x.float(), dim=-1)
    with torch.no_grad():
        teacher_log_probs = F.log_softmax(logits_xo.float(), dim=-1)

    student_topk, topk_idx = torch.topk(student_log_probs, k=K, dim=-1)
    teacher_topk = torch.gather(teacher_log_probs, dim=-1, index=topk_idx)

    if updater.config.distillation_add_tail:
        student_topk = _add_tail(student_topk)
        teacher_topk = _add_tail(teacher_topk)
    else:
        student_topk = _renorm_topk(student_topk)
        teacher_topk = _renorm_topk(teacher_topk)

    per_token_kl = F.kl_div(
        teacher_topk, student_topk, reduction="none", log_target=True,
    ).sum(dim=-1)
    loss = (per_token_kl * mask_f).sum() / total_tokens

    metrics = {
        "kl_mean": (per_token_kl.detach() * mask_f).sum().item() / total_tokens.item(),
        "policy_logp_mean": (logps_x.detach() * mask_f).sum().item() / total_tokens.item(),
        "completion_tokens": int(total_tokens.item()),
        "loss_mode": "full_distillation",
    }
    return loss, metrics


def opsd_forward_kl_clip_loss(
    updater,
    x_text: str,
    xo_text: str,
    completion_ids: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Chunked float32 full-vocab forward KL with OPSD pointwise clipping before vocab summation."""
    _, teacher_logits, student_logps, mask, student_logits = _score_teacher_and_student(
        updater, x_text, xo_text, completion_ids, need_logits=True,
    )

    pointwise_clip = float(updater.config.pointwise_clip)
    seq_len = student_logits.size(1)
    vocab_size = student_logits.size(-1)
    per_token_chunks = []
    clipped_chunks = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        s_logp = F.log_softmax(student_logits[:, start:end, :].float(), dim=-1)
        with torch.no_grad():
            t_logp = F.log_softmax(teacher_logits[:, start:end, :].float(), dim=-1)
            t_probs = t_logp.exp()
        pointwise = t_probs * (t_logp - s_logp)
        per_token_chunks.append(pointwise.clamp(max=pointwise_clip).sum(dim=-1))
        clipped_chunks.append((pointwise.detach() > pointwise_clip).float().sum(dim=-1))

    per_token_kl = torch.cat(per_token_chunks, dim=1)
    clipped_per_token = torch.cat(clipped_chunks, dim=1)

    mask_f = mask.float()
    total_tokens = mask_f.sum().clamp(min=1.0)
    loss = (per_token_kl * mask_f).sum() / total_tokens

    metrics = {
        "forward_kl_mean": (per_token_kl.detach() * mask_f).sum().item() / total_tokens.item(),
        "pointwise_clip_fraction": (
            (clipped_per_token * mask_f).sum().item() / (total_tokens.item() * vocab_size)
        ),
        "policy_logp_mean": (student_logps.detach() * mask_f).sum().item() / total_tokens.item(),
        "completion_tokens": int(total_tokens.item()),
        "loss_mode": "opsd_forward_kl_clip",
    }
    return loss, metrics


def jsd_loss(
    updater,
    x_text: str,
    xo_text: str,
    completion_ids: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Chunked float32 full-vocab Generalized JSD ``JSD_beta(p_T || p_S)``.

    Boundary values map to exact full-vocab KL divergences:
      - ``beta = 1.0`` -> Forward KL ``KL(p_T || p_S)``
      - ``beta = 0.0`` -> Reverse KL ``KL(p_S || p_T)``
      - ``0 < beta < 1`` -> ``beta * KL(p_T || M) + (1 - beta) * KL(p_S || M)``
    """
    teacher_logps, teacher_logits, student_logps, mask, student_logits = _score_teacher_and_student(
        updater, x_text, xo_text, completion_ids, need_logits=True,
    )

    beta = float(updater.config.jsd_beta)
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"jsd_beta must be in [0, 1], got {beta}")
    is_interior = 0.0 < beta < 1.0
    log_beta = math.log(beta) if is_interior else 0.0
    log_1m_beta = math.log(1.0 - beta) if is_interior else 0.0

    seq_len = student_logits.size(1)
    per_token_chunks = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        s_logp = F.log_softmax(student_logits[:, start:end, :].float(), dim=-1)
        with torch.no_grad():
            t_logp = F.log_softmax(teacher_logits[:, start:end, :].float(), dim=-1)
        if beta == 1.0:
            chunk_div = F.kl_div(s_logp, t_logp, reduction="none", log_target=True).sum(dim=-1)
        elif beta == 0.0:
            chunk_div = F.kl_div(t_logp, s_logp, reduction="none", log_target=True).sum(dim=-1)
        else:
            m_logp = torch.logaddexp(t_logp + log_beta, s_logp + log_1m_beta)
            kl_t = F.kl_div(m_logp, t_logp, reduction="none", log_target=True).sum(dim=-1)
            kl_s = F.kl_div(m_logp, s_logp, reduction="none", log_target=True).sum(dim=-1)
            chunk_div = beta * kl_t + (1.0 - beta) * kl_s
        per_token_chunks.append(chunk_div)

    per_token_jsd = torch.cat(per_token_chunks, dim=1)
    mask_f = mask.float()
    total_tokens = mask_f.sum().clamp(min=1.0)
    loss = (per_token_jsd * mask_f).sum() / total_tokens

    per_token_diff = teacher_logps - student_logps.detach()
    metrics = {
        "jsd_mean": (per_token_jsd.detach() * mask_f).sum().item() / total_tokens.item(),
        "signal_mean": (per_token_diff * mask_f).sum().item() / total_tokens.item(),
        "policy_logp_mean": (student_logps.detach() * mask_f).sum().item() / total_tokens.item(),
        "critic_logp_mean": (teacher_logps * mask_f).sum().item() / total_tokens.item(),
        "completion_tokens": int(total_tokens.item()),
        "loss_mode": "jsd",
        "token_debug": _build_token_debug(
            updater,
            completion_ids,
            student_logps,
            teacher_logps,
            per_token_diff,
            extra={"jsd": per_token_jsd[0].detach().cpu().tolist()},
        ),
    }
    return loss, metrics


def _compute_token_logprobs(
    updater,
    context_text: str,
    completion_ids: torch.Tensor,
    need_grad: bool = False,
    need_logits: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Per-token log-probs of ``completion_ids`` given a rendered context string."""
    tokenizer = updater.tokenizer
    max_ctx_tokens = max(
        int(updater.config.max_input_tokens),
        int(getattr(updater.config, "teacher_exemplar_tokens", 0)) + _TEACHER_CONTEXT_HEADROOM,
    )

    old_pad_side, old_trunc_side = tokenizer.padding_side, tokenizer.truncation_side
    try:
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"
        enc = tokenizer(
            [context_text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_ctx_tokens,
            add_special_tokens=False,
        ).to(updater.device)
    finally:
        tokenizer.padding_side = old_pad_side
        tokenizer.truncation_side = old_trunc_side

    y_ids = completion_ids.to(updater.device)
    y_mask = torch.ones_like(y_ids)
    input_ids = torch.cat([enc["input_ids"], y_ids], dim=1)
    attention_mask = torch.cat([enc["attention_mask"], y_mask], dim=1)

    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        logits = updater.model(input_ids=input_ids, attention_mask=attention_mask).logits

    logits_shifted = logits[:, :-1, :]
    labels = input_ids[:, 1:]

    seq_len_y = y_ids.size(1)
    logits_y = logits_shifted[:, -seq_len_y:, :]
    labels_y = labels[:, -seq_len_y:].masked_fill(y_mask == 0, -100)

    B, C, V = logits_y.shape
    nll = F.cross_entropy(
        logits_y.reshape(B * C, V),
        labels_y.reshape(B * C),
        reduction="none",
        ignore_index=-100,
    ).reshape(B, C)
    per_token_logps = -nll

    k = updater.config.ignore_first_k
    if k > 0 and seq_len_y > k:
        per_token_logps = per_token_logps[:, k:]
        y_mask = y_mask[:, k:]
        if need_logits:
            logits_y = logits_y[:, k:, :]

    return per_token_logps, y_mask, (logits_y if need_logits else None)


def _add_tail(log_probs: torch.Tensor) -> torch.Tensor:
    """Append log-prob of the tail ``(1 - sum(top_k_probs))`` as a K+1th entry."""
    log_s = torch.logsumexp(log_probs, dim=-1, keepdim=True).clamp(max=-1e-7)
    tail_log = torch.log(-torch.expm1(log_s))
    return torch.cat([log_probs, tail_log], dim=-1)


def _renorm_topk(log_probs: torch.Tensor) -> torch.Tensor:
    """Renormalize top-k log-probs to form a valid distribution."""
    return log_probs - torch.logsumexp(log_probs, dim=-1, keepdim=True)
