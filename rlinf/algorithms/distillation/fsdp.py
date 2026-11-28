# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Differentiable distribution losses on the model output vocabulary."""

from dataclasses import dataclass
from math import log

import torch
from torch import Tensor

from .config import DISTRIBUTION_MODES, DistillationLossConfig


@dataclass
class DistillationDistributionOutput:
    """Per-token objectives and probability-mass diagnostics."""

    distribution_losses: Tensor
    student_mass: Tensor
    teacher_mass: Tensor
    tail_loss: Tensor


def full_support_padding(
    teacher_mass: Tensor, padding: Tensor | None, valid_mask: Tensor
) -> Tensor:
    """Validate the mass of the effective vocabulary and its padding bucket."""
    if padding is None:
        padding = torch.full_like(teacher_mass, -torch.inf)
    elif padding.shape != teacher_mass.shape:
        raise ValueError("Expected one Teacher padding logprob per target position")
    padding = padding.detach().float()
    valid_padding = padding[valid_mask]
    mass = teacher_mass[valid_mask] + valid_padding.exp()
    if (valid_padding.isnan() | (valid_padding > 0)).any() or not torch.allclose(
        mass, torch.ones_like(mass), atol=1e-5, rtol=0
    ):
        raise ValueError("Full Teacher probabilities and padding mass must sum to one")
    return torch.where(valid_mask, padding, -torch.inf)


def padding_kl(
    teacher_logprob: Tensor, student_logprob: Tensor, *, reverse: bool, eps: float
) -> Tensor:
    """Compute the padding contribution with an epsilon log for zero denominators."""
    weight, denominator = (
        (student_logprob, teacher_logprob)
        if reverse
        else (teacher_logprob, student_logprob)
    )
    log_weight = torch.where(weight.isneginf(), 0.0, weight)
    log_denominator = torch.where(denominator.isneginf(), log(eps), denominator)
    return weight.exp() * (log_weight - log_denominator)


def compute_distribution_loss(
    logits: Tensor,
    teacher_ids: Tensor | None,
    teacher_logprobs: Tensor,
    config: DistillationLossConfig,
    *,
    valid_mask: Tensor | None = None,
    effective_vocab_size: int | None = None,
    teacher_padding_logprob: Tensor | None = None,
) -> DistillationDistributionOutput:
    """Compute sparse or full KL over the complete model output vocabulary.

    Args:
        logits: Student logits with vocabulary in the last dimension.
        teacher_ids: Fixed support IDs, or None for ordered full targets.
        teacher_logprobs: Frozen probabilities on the selected support.
        config: Direction, tail and clamp settings.
        valid_mask: Trainable positions, excluding padding and context.
        effective_vocab_size: Number of valid tokenizer IDs.
        teacher_padding_logprob: Full-head mass outside the effective IDs.

    Returns:
        Loss and probability masses with the vocabulary dimension reduced.
    """
    mode = config.canonical_loss_mode
    if mode not in DISTRIBUTION_MODES:
        raise ValueError(f"Expected a distribution loss, got {mode}")
    if logits.shape[:-1] != teacher_logprobs.shape[:-1]:
        raise ValueError("Student and Teacher token dimensions must match")
    mask = (
        torch.ones_like(logits[..., 0], dtype=torch.bool)
        if valid_mask is None
        else valid_mask.bool()
    )
    if mask.shape != logits.shape[:-1]:
        raise ValueError("valid_mask must match Student token dimensions")
    z = torch.where(mask.unsqueeze(-1), logits.float(), 0.0)
    t = torch.where(mask.unsqueeze(-1), teacher_logprobs.detach().float(), 0.0)
    if not torch.isfinite(z).all() or not torch.isfinite(t).all():
        raise ValueError(
            "Expected finite Student logits and Teacher logprobs at valid positions"
        )
    log_z = torch.logsumexp(z, dim=-1, keepdim=True)
    head_size = z.shape[-1]
    vocab_size = head_size if effective_vocab_size is None else effective_vocab_size
    if not 1 <= vocab_size <= head_size:
        raise ValueError(
            f"Expected effective vocabulary in [1, {head_size}], got {vocab_size}"
        )
    full = teacher_ids is None
    if full:
        if config.topk != -1 or t.shape[-1] != vocab_size:
            raise ValueError(
                f"Full targets require topk=-1 and {vocab_size} effective vocabulary columns"
            )
        qlog = z[..., :vocab_size] - log_z
    else:
        if (
            config.topk == -1
            or teacher_ids.shape != t.shape
            or t.shape[-1] != config.topk
            or config.topk > vocab_size
        ):
            raise ValueError(
                "Sparse targets must have the configured positive K IDs and probabilities"
            )
        if teacher_ids.dtype != torch.long:
            raise ValueError("Teacher IDs must have dtype int64")
        ids = torch.where(mask.unsqueeze(-1), teacher_ids, 0)
        selected = ids[mask]
        if ((selected < 0) | (selected >= vocab_size)).any():
            raise ValueError(
                "Teacher IDs must belong to the Student effective vocabulary"
            )
        ordered = selected.sort(dim=-1).values
        if (ordered[..., 1:] == ordered[..., :-1]).any():
            raise ValueError(
                "Teacher support must contain unique IDs at every valid position"
            )
        qlog = z.gather(-1, ids) - log_z
    p, q = t.exp(), qlog.exp()
    pmass, qmass = p.sum(-1), q.sum(-1)
    if (pmass[mask] > 1 + 1e-5).any():
        raise ValueError(
            "Teacher probabilities must retain full-vocabulary normalization"
        )
    full_support = full or config.topk == vocab_size
    if full_support:
        teacher_padding_logprob = full_support_padding(
            pmass, teacher_padding_logprob, mask
        )
    reverse = mode.startswith("reverse")
    if config.log_prob_min_clamp is not None:
        qlog = qlog.clamp_min(config.log_prob_min_clamp)
        t = t.clamp_min(config.log_prob_min_clamp)
        p = t.exp()
    loss = (q * (qlog - t) if reverse else p * (t - qlog)).sum(-1)
    tail = loss * 0
    if full or (full_support and mode.endswith("_tail")):
        qtail_log = (
            z[..., vocab_size:].logsumexp(-1) - log_z.squeeze(-1)
            if vocab_size < head_size
            else torch.full_like(loss, -torch.inf)
        )
        tail = padding_kl(
            teacher_padding_logprob,
            qtail_log,
            reverse=reverse,
            eps=config.tail_mass_eps,
        )
        loss = loss + tail
    elif mode.endswith("_tail"):
        ptail = (1 - pmass).clamp_min(0)
        outside = torch.ones_like(z, dtype=torch.bool).scatter(-1, ids, False)
        # Every row has at least one outside ID; logsumexp stays finite.
        qtail_log = torch.logsumexp(
            z.masked_fill(~outside, -torch.inf), -1
        ) - log_z.squeeze(-1)
        qtail = qtail_log.exp()
        if reverse:
            tail = qtail * (qtail_log - ptail.clamp_min(config.tail_mass_eps).log())
        else:
            safe_p = torch.where(ptail > 0, ptail, 1.0)
            tail = ptail * (safe_p.log() - qtail.clamp_min(config.tail_mass_eps).log())
        loss = loss + tail
    if mode == "forward_kl_topk":
        loss = loss.clamp_min(0)
    return DistillationDistributionOutput(
        torch.where(mask, loss, 0.0),
        torch.where(mask, qmass, 0.0),
        torch.where(mask, pmass, 0.0),
        torch.where(mask, tail, 0.0),
    )
