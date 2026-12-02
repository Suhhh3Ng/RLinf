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

"""Teacher scoring contracts aligned to predicted token positions."""

from dataclasses import dataclass, replace
from typing import Literal

import torch


@dataclass(frozen=True)
class SampleContext:
    """Student sample and frozen Teacher assignment shared by its turns."""

    group_id: str
    sample_id: str
    teacher_key: str
    teacher_index: int


def teacher_targets_to_batch(
    targets: list["TeacherTargets"],
    prompt_lengths: list[int],
    response_lengths: list[int],
    sequence_length: int | None,
    *,
    response_only: bool,
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    """Align CPU targets using the same sequence spans as the Student batch.

    When ``sequence_length`` is ``None``, token fields are returned as real-length
    CPU row lists matching ``DynamicActorBatch``; otherwise they are padded to
    ``sequence_length``.
    """
    if (
        not targets
        or len(targets) != len(prompt_lengths)
        or len(targets) != len(response_lengths)
    ):
        raise ValueError("Expected one Teacher target per Student sequence")
    identity = {
        (
            t.token_ids is None,
            t.target_format,
            t.student_policy_version,
            t.logprobs.shape[-1],
            t.teacher_padding_logprob is not None,
        )
        for t in targets
    }
    if len(identity) != 1:
        raise ValueError(
            "Expected compatible Teacher target formats, widths and Student versions"
        )
    identities = {}
    teacher_indices = {}
    for target in targets:
        if target.context and target.context.teacher_key != target.teacher_key:
            raise ValueError(
                f"Teacher target for {target.request_id} disagrees with sample route"
            )
        if (
            teacher_indices.setdefault(target.teacher_index, target.teacher_key)
            != target.teacher_key
        ):
            raise ValueError(
                "Expected a distinct index for each Teacher in a mixed batch"
            )
        identity = (target.model_fingerprint, target.teacher_index)
        if identities.setdefault(target.teacher_key, identity) != identity:
            raise ValueError(
                f"Teacher {target.teacher_key!r} changed identity within a batch"
            )
    has_token_ids = targets[0].token_ids is not None
    has_padding = targets[0].teacher_padding_logprob is not None
    is_mc = targets[0].target_format == "mc"
    if is_mc and any(
        target.behavior_logprobs is None
        or target.behavior_logprobs.shape != target.logprobs.shape
        for target in targets
    ):
        raise ValueError(
            "MC targets require rollout behavior logprobs for every candidate"
        )
    if sequence_length is None:
        logprobs_rows: list[torch.Tensor] = []
        valid_mask_rows: list[torch.Tensor] = []
        token_ids_rows: list[torch.Tensor] = []
        behavior_rows: list[torch.Tensor] = []
        padding_rows: list[torch.Tensor] = []
        for index, (target, prompt, response) in enumerate(
            zip(targets, prompt_lengths, response_lengths)
        ):
            start = prompt if response_only else 0
            end = prompt + response
            if target.logprobs.shape[0] != end:
                raise ValueError(
                    f"Teacher sequence {index}: expected original length {end}, got {target.logprobs.shape[0]}"
                )
            logprobs_rows.append(target.logprobs[start:end].detach().cpu().clone())
            valid_mask_rows.append(target.valid_mask[start:end].detach().cpu().clone())
            if has_token_ids:
                token_ids_rows.append(
                    target.token_ids[start:end].detach().cpu().clone()
                )
            if is_mc:
                behavior_rows.append(
                    target.behavior_logprobs[start:end].detach().cpu().clone()
                )
            if has_padding:
                padding_rows.append(
                    target.teacher_padding_logprob[start:end].detach().cpu().clone()
                )
        result: dict[str, torch.Tensor | list[torch.Tensor]] = {
            "teacher_logprobs": logprobs_rows,
            "teacher_valid_mask": valid_mask_rows,
            "teacher_index": torch.tensor([target.teacher_index for target in targets]),
        }
        if has_token_ids:
            result["teacher_token_ids"] = token_ids_rows
        if is_mc:
            result["distillation_behavior_logprobs"] = behavior_rows
        if has_padding:
            result["teacher_padding_logprob"] = padding_rows
        return result

    width = targets[0].logprobs.shape[-1]
    shape = (len(targets), sequence_length, width)
    result = {
        "teacher_logprobs": torch.zeros(shape, dtype=torch.float32),
        "teacher_valid_mask": torch.zeros(shape[:2], dtype=torch.bool),
        "teacher_index": torch.tensor([target.teacher_index for target in targets]),
    }
    if has_token_ids:
        result["teacher_token_ids"] = torch.zeros(shape, dtype=torch.long)
    if has_padding:
        result["teacher_padding_logprob"] = torch.full(
            shape[:2], -torch.inf, dtype=torch.float32
        )
    if is_mc:
        result["distillation_behavior_logprobs"] = torch.zeros(
            shape, dtype=torch.float32
        )
    for index, (target, prompt, response) in enumerate(
        zip(targets, prompt_lengths, response_lengths)
    ):
        start = prompt if response_only else 0
        end = prompt + response
        length = end - start
        if length > sequence_length or target.logprobs.shape[0] != end:
            raise ValueError(
                f"Teacher sequence {index}: expected original length {end} fitting batch width {sequence_length}, got {target.logprobs.shape[0]}"
            )
        result["teacher_logprobs"][index, :length] = target.logprobs[start:end]
        result["teacher_valid_mask"][index, :length] = target.valid_mask[start:end]
        if has_padding:
            result["teacher_padding_logprob"][index, :length] = (
                target.teacher_padding_logprob[start:end]
            )
        if is_mc:
            result["distillation_behavior_logprobs"][index, :length] = (
                target.behavior_logprobs[start:end]
            )
        if target.token_ids is not None:
            result["teacher_token_ids"][index, :length] = target.token_ids[start:end]
    return result


@dataclass(frozen=True)
class TeacherScoreRequest:
    """Unpadded original context and trainable target positions."""

    request_id: str
    sample_id: str
    group_id: str
    teacher_key: str
    input_ids: tuple[int, ...]
    response_mask: tuple[bool, ...]
    topk: int | None
    tokenizer_fingerprint: str
    selected_token_ids: tuple[tuple[int, ...], ...] | None = None
    student_policy_version: str | None = None
    mc_k: int = 1

    @property
    def target_format(self) -> str:
        if self.mc_k > 1:
            return "mc"
        return (
            "sampled" if self.topk is None else "full" if self.topk == -1 else "sparse"
        )

    def width(self, vocab_size: int) -> int:
        """Number of scores returned per target position."""
        return vocab_size if self.topk == -1 else self.topk or self.mc_k

    def validate(self, vocab_size: int) -> None:
        """Reject malformed requests before entering an inference backend."""
        prefix = f"Teacher request {self.request_id} ({self.teacher_key})"
        if not self.input_ids or len(self.input_ids) != len(self.response_mask):
            raise ValueError(f"{prefix}: expected equal nonempty token/mask lengths")
        if any(type(i) is not int or not 0 <= i < vocab_size for i in self.input_ids):
            raise ValueError(
                f"{prefix}: input IDs must belong to vocabulary of size {vocab_size}"
            )
        if self.topk is not None and (
            type(self.topk) is not int
            or self.topk != -1
            and not 1 <= self.topk <= vocab_size
        ):
            raise ValueError(
                f"{prefix}: expected K in [1, {vocab_size}], -1 or None; got {self.topk}"
            )
        if type(self.mc_k) is not int or self.mc_k < 1:
            raise ValueError(f"{prefix}: expected a positive integer mc_k")
        mc = self.mc_k > 1
        if mc and (self.topk is not None or self.selected_token_ids is None):
            raise ValueError(
                f"{prefix}: MC scoring requires rollout candidates and topk=None"
            )
        if self.selected_token_ids is not None:
            if not mc and (
                self.topk is None or self.topk == -1 or not self.student_policy_version
            ):
                raise ValueError(
                    f"{prefix}: selected IDs require positive K and a Student version"
                )
            if len(self.selected_token_ids) != len(self.input_ids):
                raise ValueError(
                    f"{prefix}: selected IDs must match the sequence length"
                )
            width = self.width(vocab_size)
            for token, row, active in zip(
                self.input_ids, self.selected_token_ids, self.response_mask, strict=True
            ):
                if len(row) != width:
                    raise ValueError(f"{prefix}: expected {width} IDs per position")
                if active and mc and row[0] != token:
                    raise ValueError(
                        f"{prefix}: MC column zero must contain the generated token"
                    )
                if any(type(i) is not int or not 0 <= i < vocab_size for i in row):
                    raise ValueError(
                        f"{prefix}: selected IDs must belong to the model output vocabulary"
                    )
                if active and not mc and len(set(row)) != width:
                    raise ValueError(
                        f"{prefix}: top-k requires unique model output vocabulary IDs"
                    )


@dataclass
class TeacherTargets:
    """CPU targets; row t describes the probability of token t given its prefix."""

    request_id: str
    teacher_key: str
    model_fingerprint: str
    target_format: Literal["sampled", "sparse", "full", "mc"]
    student_policy_version: str | None
    token_ids: torch.Tensor | None
    logprobs: torch.Tensor
    valid_mask: torch.Tensor
    context: SampleContext | None = None
    behavior_logprobs: torch.Tensor | None = None
    teacher_padding_logprob: torch.Tensor | None = None

    @property
    def teacher_index(self) -> int:
        """Return the run-wide model index, defaulting to zero for legacy single-Teacher targets."""
        return self.context.teacher_index if self.context else 0

    def slice_head(self, end: int) -> "TeacherTargets":
        """Return views of the target tensors through the exclusive position end.

        Args:
            end: Number of original token positions to retain.

        Raises:
            ValueError: The retained length is outside the sequence.
        """
        length = self.logprobs.shape[0]
        if type(end) is not int or not 0 < end <= length:
            raise ValueError(
                f"Expected a target slice end in [1, {length}], found {end!r}."
            )
        return replace(
            self,
            logprobs=self.logprobs[:end],
            valid_mask=self.valid_mask[:end],
            token_ids=self.token_ids[:end] if self.token_ids is not None else None,
            behavior_logprobs=self.behavior_logprobs[:end]
            if self.behavior_logprobs is not None
            else None,
            teacher_padding_logprob=self.teacher_padding_logprob[:end]
            if self.teacher_padding_logprob is not None
            else None,
        )

    def mask_prefix(self, prefix_len: int) -> "TeacherTargets":
        """Mask the first prefix_len positions and share the original scores.

        Args:
            prefix_len: Number of original token positions to invalidate.

        Raises:
            ValueError: The prefix length is outside the sequence.
        """
        length = self.valid_mask.shape[0]
        if type(prefix_len) is not int or not 0 <= prefix_len <= length:
            raise ValueError(
                f"Expected a target prefix length in [0, {length}], found {prefix_len!r}."
            )
        mask = self.valid_mask.clone()
        mask[:prefix_len] = False
        return replace(self, valid_mask=mask)

    def validate(
        self,
        request: TeacherScoreRequest,
        vocab_size: int,
        head_size: int | None = None,
    ) -> None:
        """Check response identity, support and positional alignment."""
        request.validate(vocab_size)
        head_size = vocab_size if head_size is None else head_size
        prefix = f"Teacher response {request.request_id} ({request.teacher_key})"
        if (self.request_id, self.teacher_key, self.student_policy_version) != (
            request.request_id,
            request.teacher_key,
            request.student_policy_version,
        ):
            raise ValueError(f"{prefix}: response identity or Student version mismatch")
        expected_format = request.target_format
        width = request.width(vocab_size)
        if self.target_format != expected_format or self.logprobs.shape != (
            len(request.input_ids),
            width,
        ):
            raise ValueError(
                f"{prefix}: expected {expected_format} shape {(len(request.input_ids), width)}, got {self.target_format} {tuple(self.logprobs.shape)}"
            )
        if (
            self.logprobs.device.type != "cpu"
            or self.logprobs.dtype != torch.float32
            or self.logprobs.requires_grad
        ):
            raise ValueError(f"{prefix}: expected detached CPU float32 probabilities")
        if (
            self.valid_mask.device.type != "cpu"
            or self.valid_mask.dtype != torch.bool
            or self.valid_mask.shape != (len(request.input_ids),)
        ):
            raise ValueError(
                f"{prefix}: expected CPU bool validity mask matching sequence length"
            )
        expected_mask = torch.tensor(request.response_mask, dtype=torch.bool)
        expected_mask[0] = False
        if not torch.equal(self.valid_mask, expected_mask):
            raise ValueError(
                f"{prefix}: valid target positions differ from the request"
            )
        valid_scores = self.logprobs[self.valid_mask]
        if not self.model_fingerprint or not torch.isfinite(valid_scores).all():
            raise ValueError(
                f"{prefix}: expected model fingerprint and finite probabilities"
            )
        if expected_format == "full":
            if self.token_ids is not None:
                raise ValueError(f"{prefix}: full targets must omit repeated token IDs")
        else:
            ids = self.token_ids
            if (
                ids is None
                or ids.device.type != "cpu"
                or ids.dtype != torch.long
                or ids.shape != self.logprobs.shape
            ):
                raise ValueError(f"{prefix}: expected matching CPU int64 token IDs")
            if ((ids < 0) | (ids >= vocab_size)).any():
                raise ValueError(
                    f"{prefix}: target IDs must belong to the model output vocabulary"
                )
            rows = ids[self.valid_mask]
            if expected_format == "sparse":
                ordered = rows.sort(-1).values
                if (ordered[:, 1:] == ordered[:, :-1]).any():
                    raise ValueError(f"{prefix}: target support contains duplicate IDs")
            expected_ids = request.selected_token_ids
            if expected_format == "sampled":
                expected_ids = tuple((i,) for i in request.input_ids)
            if expected_ids is not None and not torch.equal(
                rows, torch.tensor(expected_ids, dtype=torch.long)[self.valid_mask]
            ):
                raise ValueError(f"{prefix}: target IDs differ from requested IDs")
        has_full_support = request.topk in (-1, vocab_size)
        padding = self.teacher_padding_logprob
        if has_full_support:
            if (
                padding is None
                or padding.shape != self.valid_mask.shape
                or padding.device.type != "cpu"
                or padding.dtype != torch.float32
                or padding.requires_grad
            ):
                raise ValueError(
                    f"{prefix}: expected a CPU float32 padding logprob per position"
                )
            padding = padding[self.valid_mask]
            if (
                (head_size < vocab_size)
                or (padding.isnan() | (padding > 0)).any()
                or (head_size == vocab_size and not torch.isneginf(padding).all())
            ):
                raise ValueError(
                    f"{prefix}: invalid padding mass for head size {head_size}"
                )
        elif padding is not None:
            raise ValueError(
                f"{prefix}: padding logprobs require full effective vocabulary support"
            )
        if expected_format == "mc":
            if (valid_scores > 1e-5).any():
                raise ValueError(f"{prefix}: expected nonpositive MC log probabilities")
            return
        masses = valid_scores.exp().sum(-1, dtype=torch.float64)
        if (masses > 1 + 1e-5).any() or (
            has_full_support
            and not torch.allclose(
                masses + padding.double().exp(),
                torch.ones_like(masses),
                atol=1e-5,
                rtol=0,
            )
        ):
            raise ValueError(
                f"{prefix}: probabilities must retain full-vocabulary normalization"
            )
