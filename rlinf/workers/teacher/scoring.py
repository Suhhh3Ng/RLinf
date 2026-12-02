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

"""Attach Teacher targets to original reasoning and Agent trajectories."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING
from uuid import uuid4

import torch
from omegaconf import DictConfig

from rlinf.algorithms.distillation.config import build_distillation_plan
from rlinf.data.schema.distillation import (
    SampleContext,
    TeacherScoreRequest,
    TeacherTargets,
)

from .backend import tokenizer_vocab_mapping, validate_student_vocab
from .client import TeacherClient

if TYPE_CHECKING:
    from rlinf.workers.agent.agent_loop import AgentLoopOutput


def student_head_size(cfg: DictConfig) -> int:
    """Read the physical output width from the Student rollout model."""
    from transformers import AutoConfig

    model = cfg.rollout.model
    return (
        AutoConfig.from_pretrained(
            model.model_path, trust_remote_code=model.get("trust_remote_code", False)
        )
        .get_text_config()
        .vocab_size
    )


def rollout_vocabulary(cfg, tokenizer, plan) -> tuple[int, int]:
    """Return the effective vocabulary and native top-k request width."""
    head = student_head_size(cfg)
    _, vocab = tokenizer_vocab_mapping(tokenizer, head)
    if plan.topk is not None and plan.topk > vocab:
        raise ValueError(
            f"Expected top-k at most {vocab} valid token IDs, got {plan.topk}"
        )
    count = min(head, plan.topk + head - vocab) if plan.need_rollout_topk else 0
    return vocab, count


def select_rollout_topk(
    rows: list | None, response_length: int, topk: int, vocab_size: int, count: int
) -> tuple[tuple[int, ...], ...]:
    """Keep the first K effective IDs from each native top-ranked row."""
    if rows is None or len(rows) != response_length:
        raise ValueError("Student rollout top-k rows must match the response length")
    selected = []
    for row in rows:
        values = (
            [
                int(i)
                for i, value in sorted(row.items(), key=lambda item: item[1].rank)
                if 1 <= value.rank <= count
            ]
            if isinstance(row, dict)
            else [int(item[1]) for item in row[:count]]
        )
        ids = tuple(dict.fromkeys(i for i in values if 0 <= i < vocab_size))[:topk]
        if len(ids) != topk:
            raise ValueError(
                f"Expected {topk} valid Student top-k IDs, found {len(ids)} in {count} candidates"
            )
        selected.append(ids)
    return tuple(selected)


def valid_response_length(ids: Sequence[int], vocab_size: int) -> int:
    """Return the prefix length before the first token outside the tokenizer."""
    return next(
        (i for i, token in enumerate(ids) if not 0 <= token < vocab_size), len(ids)
    )


def read_mc_samples(result: dict, mc_k: int) -> list[tuple[list[int], list[float]]]:
    """Join the emitted token and its behavior score with the other draws at that position."""
    if not result["output_ids"]:
        return []
    meta = result["meta_info"]
    rows = []
    for token, actual, ids, scores in zip(
        result["output_ids"],
        meta["output_token_logprobs"],
        meta["mc_extra_ids"],
        meta["mc_extra_logprobs"],
        strict=True,
    ):
        if token != actual[1] or len(ids) != mc_k - 1 or len(scores) != len(ids):
            raise ValueError(
                "MC candidates must align with the actual generated tokens"
            )
        rows.append(([token, *ids], [actual[0], *scores]))
    return rows


class RolloutTeacherScorer:
    """One connection owner per rollout or Agent worker."""

    def __init__(self, cfg, endpoints, tokenizer):
        self.plan = build_distillation_plan(cfg)
        self.client = TeacherClient(
            endpoints, remember_completed=not self.plan.separate_async
        )
        self.tokenizer = tokenizer
        self.fingerprint, self.vocab_size = validate_student_vocab(
            tokenizer, student_head_size(cfg), endpoints, self.plan.topk
        )
        self.teacher_key = (
            endpoints[0].teacher_key if len(self.client.endpoints) == 1 else None
        )
        if set(self.plan.teacher_keys) != self.client.endpoints.keys():
            raise ValueError("Expected a ready endpoint for every configured Teacher")
        self.student_policy_version = "0"

    def validate_prompt(self, prompt_ids: Sequence[int]) -> None:
        """Reject out-of-vocabulary IDs in the input to a new trajectory."""
        if valid_response_length(prompt_ids, self.vocab_size) != len(prompt_ids):
            raise ValueError(f"Expected Student prompt IDs in [0, {self.vocab_size})")

    def request(
        self,
        input_ids,
        response_mask,
        *,
        selected_token_ids=None,
        sample_id=None,
        context: SampleContext | None = None,
        turn_index=0,
    ):
        """Build a position-aligned request without decoding or re-tokenizing."""
        teacher_key = context.teacher_key if context else self.teacher_key
        if teacher_key is None:
            raise ValueError("Multi-Teacher scoring requires a frozen sample context")
        return TeacherScoreRequest(
            request_id=f"{context.sample_id}/{turn_index}" if context else uuid4().hex,
            sample_id=context.sample_id if context else sample_id or uuid4().hex,
            group_id=context.group_id if context else sample_id or "",
            teacher_key=teacher_key,
            input_ids=tuple(input_ids),
            response_mask=tuple(bool(v) for v in response_mask),
            topk=self.plan.topk,
            mc_k=self.plan.mc_k,
            tokenizer_fingerprint=self.fingerprint,
            selected_token_ids=selected_token_ids,
            student_policy_version=self.student_policy_version
            if self.plan.need_rollout_topk
            else None,
        )

    async def score_agent_output(self, output, context: SampleContext | None = None):
        """Score trainable turns independently using their actual private context."""
        from rlinf.workers.agent.agent_loop import MultiAgentLoopOutput

        dynamic = isinstance(output, MultiAgentLoopOutput)
        turns = output.single_turn_outputs if dynamic else [output]
        tainted = set()
        previous = None
        for turn in turns:
            self._prepare_agent_turn(turn, previous, tainted, dynamic=dynamic)
            previous = turn

        await asyncio.gather(
            *(
                self._score_agent_turn(index, turn, context)
                for index, turn in enumerate(turns)
                if not turn.extra_fields.get("not_training", False)
            )
        )
        return output

    def _prepare_agent_turn(
        self,
        turn: AgentLoopOutput,
        previous: AgentLoopOutput | None,
        tainted: set[int],
        *,
        dynamic: bool,
    ) -> None:
        parents = turn.training_dependencies
        if parents is None:
            parents = () if previous is None else (previous,)
        if any(id(parent) in tainted for parent in parents) or (
            previous is not None
            and valid_response_length(turn.prompt_ids, self.vocab_size)
            != len(turn.prompt_ids)
        ):
            tainted.add(id(turn))
            turn.extra_fields["not_training"] = True
            return

        self.validate_prompt(turn.prompt_ids)
        length = valid_response_length(turn.response_ids, self.vocab_size)
        if length < len(turn.response_ids):
            tainted.add(id(turn))
            turn.distillation_truncated = True
            turn.is_end = False
            turn.response_ids = turn.response_ids[:length]
            turn.response_text = self.tokenizer.decode(turn.response_ids)
            for key in (
                "response_mask",
                "response_logprobs",
                "response_topk_token_ids",
                "response_mc_samples",
            ):
                value = getattr(turn, key)
                if value is not None:
                    setattr(turn, key, value[:length])
            if dynamic and not length:
                turn.extra_fields["not_training"] = True

    async def _score_agent_turn(
        self,
        index: int,
        turn: AgentLoopOutput,
        context: SampleContext | None,
        *,
        cancel_with_caller: bool = False,
    ) -> AgentLoopOutput:
        prompt_length = len(turn.prompt_ids)
        response_length = len(turn.response_ids)
        mask = [False] * prompt_length + list(
            turn.response_mask
            if turn.response_mask is not None
            else [True] * response_length
        )
        selected = None
        if self.plan.need_rollout_topk:
            selected = self.align_selected_ids(
                prompt_length, response_length, turn.response_topk_token_ids
            )
        turn.teacher_targets = await self._score(
            turn.prompt_ids + turn.response_ids,
            mask,
            selected,
            prompt_length=prompt_length,
            context=context,
            turn_index=index,
            mc_samples=turn.response_mc_samples if self.plan.mc_k > 1 else None,
            cancel_with_caller=cancel_with_caller,
        )
        return turn

    def align_selected_ids(
        self,
        prompt_length: int,
        response_length: int,
        selected_ids: Sequence[Sequence[int]] | None,
    ) -> tuple[tuple[int, ...], ...]:
        """Pad rollout support to the original context's target-token positions."""
        if selected_ids is None or len(selected_ids) != response_length:
            raise ValueError(
                "Student top-k IDs must come from the matching rollout response"
            )
        return ((0,) * self.plan.topk,) * prompt_length + tuple(
            tuple(row) for row in selected_ids
        )

    async def _score(
        self,
        ids,
        mask,
        selected,
        *,
        prompt_length,
        context,
        mc_samples=None,
        cancel_with_caller: bool = False,
        **kwargs,
    ):
        behavior = None
        if self.plan.mc_k > 1:
            if mc_samples is None and len(ids) == prompt_length:
                mc_samples = []
            if mc_samples is None or len(mc_samples) != len(ids) - prompt_length:
                raise ValueError(
                    "MC-K requires matching rollout candidates and behavior logprobs"
                )
            rows = [None] * prompt_length + list(mc_samples)
            k = self.plan.mc_k
            selected = []
            scores = []
            for active, row in zip(mask, rows, strict=True):
                if active and (row is None or len(row[0]) != k or len(row[1]) != k):
                    raise ValueError(
                        f"Expected {k} rollout candidates and behavior logprobs at every trained position"
                    )
                selected.append(tuple(row[0]) if active else (0,) * k)
                scores.append(row[1] if active else (0.0,) * k)
            behavior = torch.tensor(scores, dtype=torch.float32)
            if not torch.isfinite(behavior).all() or (behavior > 1e-5).any():
                raise ValueError("MC behavior logprobs must be finite and nonpositive")
            selected = tuple(selected)
        request = self.request(
            ids, mask, selected_token_ids=selected, context=context, **kwargs
        )
        if any(mask):
            target = await self.client.score(
                request, cancel_with_caller=cancel_with_caller
            )
        else:
            # Dense rollout keeps the original group size for task advantages.
            # Empty rows have no target positions and require no engine request.
            info = self.client.endpoints[request.teacher_key][0].model_info
            request.validate(self.vocab_size)
            width = request.width(self.vocab_size)
            full = request.target_format == "full"
            target = TeacherTargets(
                request.request_id,
                request.teacher_key,
                info.model_fingerprint,
                request.target_format,
                request.student_policy_version,
                None if full else torch.zeros((len(ids), width), dtype=torch.long),
                torch.zeros((len(ids), width), dtype=torch.float32),
                torch.zeros(len(ids), dtype=torch.bool),
                teacher_padding_logprob=torch.full(
                    (len(ids),), -torch.inf, dtype=torch.float32
                )
                if request.topk in (-1, self.vocab_size)
                else None,
            )
        target.context = context
        target.behavior_logprobs = behavior
        return target

    async def score_sequence(
        self,
        prompt_ids: list[int],
        response_ids: list[int],
        sample_id: str,
        selected_ids: Sequence[Sequence[int]] | None = None,
        *,
        context: SampleContext | None = None,
        mc_samples=None,
    ) -> TeacherTargets:
        """Score a completed reasoning sequence."""
        self.validate_prompt(prompt_ids)
        return await self._score(
            prompt_ids + response_ids,
            [False] * len(prompt_ids) + [True] * len(response_ids),
            sample_id=sample_id,
            prompt_length=len(prompt_ids),
            context=context,
            selected=self.align_selected_ids(
                len(prompt_ids), len(response_ids), selected_ids
            )
            if self.plan.need_rollout_topk
            else None,
            mc_samples=mc_samples,
        )

    async def close(self):
        """Release local client connections."""
        await self.client.close()


class StreamingEpisodeTeacherScorer:
    """Prepare turns in episode order and score them concurrently."""

    def __init__(
        self,
        scorer: RolloutTeacherScorer,
        context: SampleContext | None = None,
        dynamic: bool = True,
    ) -> None:
        self.scorer = scorer
        self.context = context
        self.dynamic = dynamic
        self.tainted: set[int] = set()
        self.previous_turn: AgentLoopOutput | None = None
        self.turn_index = 0

    def prepare_turn(self, turn: AgentLoopOutput) -> tuple[int, bool]:
        """Validate the next turn and return its index and training eligibility."""
        index = self.turn_index
        self.turn_index += 1
        self.scorer._prepare_agent_turn(
            turn, self.previous_turn, self.tainted, dynamic=self.dynamic
        )
        if self.dynamic and not turn.response_ids:
            turn.extra_fields["not_training"] = True
        self.previous_turn = turn
        return index, not turn.extra_fields.get("not_training", False)

    async def score_prepared_turn(
        self, index: int, turn: AgentLoopOutput
    ) -> AgentLoopOutput:
        """Attach Teacher targets to a trainable turn returned by preparation."""
        return await self.scorer._score_agent_turn(
            index, turn, self.context, cancel_with_caller=True
        )
