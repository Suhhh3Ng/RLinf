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

"""Frozen inference backend and normalization of prompt-token scores."""

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import torch

from rlinf.data.schema.distillation import TeacherScoreRequest, TeacherTargets


@dataclass(frozen=True)
class TeacherModelInfo:
    """Immutable model identity and complete output-vocabulary size."""

    model_fingerprint: str
    tokenizer_fingerprint: str
    vocab_size: int
    max_context_length: int
    vocab_mapping_fingerprint: str
    effective_vocab_size: int

    def checkpoint_identity(self) -> dict[str, str | int]:
        """Return the Teacher identity recorded by training checkpoints."""
        return {
            "model_fingerprint": self.model_fingerprint,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "vocab_size": self.vocab_size,
            "max_context_length": self.max_context_length,
        }


def tokenizer_vocab_mapping(tokenizer, head_size: int) -> tuple[str, int]:
    """Validate the effective token IDs and return their mapping hash and size."""
    vocab = tokenizer.get_vocab() | tokenizer.get_added_vocab()
    ids = set(vocab.values())
    size = len(ids)
    if not size or ids != set(range(size)):
        raise ValueError(f"Expected contiguous tokenizer IDs in [0, {size})")
    if head_size < size:
        raise ValueError(
            f"Expected output head to cover {size} tokenizer IDs, got {head_size} columns"
        )
    fingerprint = hashlib.sha256(
        json.dumps(vocab, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return fingerprint, size


def validate_student_vocab(tokenizer, head_size, endpoints, topk) -> tuple[str, int]:
    """Check that every routed Teacher can score the Student's effective IDs."""
    fingerprint, size = tokenizer_vocab_mapping(tokenizer, head_size)
    if any(
        (fingerprint, size)
        != (
            endpoint.model_info.vocab_mapping_fingerprint,
            endpoint.model_info.effective_vocab_size,
        )
        for endpoint in endpoints
    ):
        raise ValueError("Expected identical Student and Teacher token-to-ID mappings")
    if topk is not None and topk > size:
        raise ValueError(f"Expected top-k at most {size} valid token IDs, got {topk}")
    return fingerprint, size


def tokenizer_fingerprint(tokenizer) -> str:
    """Hash token mappings and special/added token semantics."""
    special = dict(tokenizer.special_tokens_map)
    if not special.get("pad_token") and special.get("eos_token"):
        special["pad_token"] = special["eos_token"]
    payload = {
        "vocab": tokenizer.get_vocab(),
        "added": tokenizer.get_added_vocab(),
        "special": special,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


class TeacherScoringBackend(ABC):
    """Own an independent frozen engine without Student weight synchronization."""

    def __init__(self, model_config, teacher_key: str):
        self.config = model_config
        self.teacher_key = teacher_key
        self.engine = None
        self.info = None
        self.model_vocab_size = None

    def load_model_info(self) -> TeacherModelInfo:
        """Load tokenizer identity before allocating the inference engine."""
        from transformers import AutoConfig

        from rlinf.models.tokenization import hf_tokenizer

        path = self.config.model_path
        trust = self.config.inference.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(path, trust_remote_code=trust)
        config = AutoConfig.from_pretrained(path, trust_remote_code=trust)
        text_config = config.get_text_config()
        self.model_vocab_size = text_config.vocab_size
        mapping, vocab = tokenizer_vocab_mapping(tokenizer, self.model_vocab_size)
        identity = tokenizer_fingerprint(tokenizer)
        weights = hashlib.sha256()
        strict_hash = bool(
            self.config.inference.get("strict_weight_fingerprint", False)
        )
        model_dir = Path(path)
        if model_dir.is_dir():
            for index_name in (
                "model.safetensors.index.json",
                "pytorch_model.bin.index.json",
            ):
                index_file = model_dir / index_name
                if index_file.is_file():
                    weights.update(index_name.encode())
                    weights.update(index_file.read_bytes())
            for shard in sorted(model_dir.glob("*")):
                if shard.suffix in {".safetensors", ".bin", ".pt"} and shard.is_file():
                    stat = shard.stat()
                    weights.update(
                        f"{shard.name}:{stat.st_size}:{stat.st_mtime_ns}".encode()
                    )
                    if strict_hash:
                        with shard.open("rb") as stream:
                            for chunk in iter(
                                lambda: stream.read(8 * 1024 * 1024), b""
                            ):
                                weights.update(chunk)
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "path": path,
                    "weights": weights.hexdigest(),
                    "revision": getattr(config, "_commit_hash", None),
                    "config": config.to_dict(),
                    "tokenizer": identity,
                },
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()
        self.info = TeacherModelInfo(
            fingerprint,
            identity,
            self.model_vocab_size,
            self.config.inference.get(
                "max_model_len", getattr(text_config, "max_position_embeddings", 32768)
            ),
            mapping,
            vocab,
        )
        return self.info

    def validate_request(self, request: TeacherScoreRequest) -> None:
        """Check identity and context capacity without exposing prompt contents."""
        if self.info is None:
            raise RuntimeError("Teacher must be initialized before scoring")
        request.validate(self.info.effective_vocab_size)
        if (
            request.teacher_key != self.teacher_key
            or request.tokenizer_fingerprint != self.info.vocab_mapping_fingerprint
        ):
            raise ValueError(
                f"Teacher request {request.request_id}: model key or tokenizer mismatch"
            )
        if len(request.input_ids) + 1 > self.info.max_context_length:
            raise ValueError(
                f"Teacher request {request.request_id}: expected context <= {self.info.max_context_length - 1}, got {len(request.input_ids)}"
            )
        self.check_payload_budget(request, 0, engine_rows=False)

    def reads_full_head(self, request: TeacherScoreRequest) -> bool:
        """Return whether this request needs all effective IDs and the padding mass."""
        return request.topk in (-1, self.info.effective_vocab_size)

    def check_payload_budget(
        self,
        request: TeacherScoreRequest,
        width: int,
        *,
        engine_rows: bool = True,
        selected_prefill: bool = False,
    ) -> None:
        """Check response and engine storage for the next scoring call."""
        length = len(request.input_ids)
        target_width = request.width(self.info.effective_vocab_size)
        response_width = target_width * (4 if request.topk == -1 else 12)
        if self.reads_full_head(request):
            response_width += 4
        estimated = length * response_width
        if engine_rows:
            # Selected next-token scoring retains only its chosen IDs across calls.
            scores = (
                length * (target_width + 1) + width + 1
                if selected_prefill
                else length * (width + 1)
            )
            estimated += 256 * scores
        budget = self.config.inference.get("max_payload_bytes", 256 * 1024 * 1024)
        if estimated > budget:
            raise ValueError(
                f"Teacher request {request.request_id}: width {width} needs an "
                f"estimated scoring payload of {estimated} bytes, budget is {budget}"
            )

    def expanded_topk_width(self, width: int) -> int:
        """Return enough head columns to cover all padding and the requested IDs."""
        return min(
            self.info.vocab_size,
            width + self.info.vocab_size - self.info.effective_vocab_size,
        )

    def needs_topk_expansion(self, request, rows) -> bool:
        """Check whether padding displaced valid candidates in any trainable row."""
        vocab = self.info.effective_vocab_size
        return any(
            active and sum(0 <= i < vocab for i in (row or ())) < request.topk
            for active, row in zip(request.response_mask[1:], rows[1:], strict=True)
        )

    async def score_response_tokens(
        self, request: TeacherScoreRequest
    ) -> TeacherTargets:
        """Score original prefixes, retaining only the requested distribution support."""
        rows = [None] * len(request.input_ids)
        self.check_payload_budget(request, self.info.vocab_size, selected_prefill=True)
        for position in range(1, len(request.input_ids)):
            if not request.response_mask[position]:
                continue
            selected = request.selected_token_ids[position]
            row = await self.score_next(
                request.input_ids[:position],
                selected,
                f"{request.request_id}-{position}",
            )
            rows[position] = {i: row[i] for i in selected}
        return self.normalize(request, rows)

    @abstractmethod
    async def score_next(
        self, prefix: tuple[int, ...], selected_ids: tuple[int, ...], request_id: str
    ) -> dict[int, float]:
        """Return selected next-token scores with full-vocabulary normalization."""

    def normalize(
        self, request: TeacherScoreRequest, rows: list[dict[int, float] | None]
    ) -> TeacherTargets:
        """Align model-normalized scores with the requested target positions."""
        self.validate_request(request)
        size = len(request.input_ids)
        if len(rows) != size:
            raise ValueError(
                f"Teacher request {request.request_id}: expected {size} score rows, got {len(rows)}"
            )
        full = request.topk == -1
        vocab = self.info.effective_vocab_size
        width = request.width(vocab)
        scores = torch.zeros((size, width), dtype=torch.float32)
        ids = None if full else torch.zeros((size, width), dtype=torch.long)
        padding = (
            scores.new_full((size,), -torch.inf)
            if self.reads_full_head(request)
            else None
        )
        mask = torch.tensor(request.response_mask, dtype=torch.bool)
        mask[0] = False
        for position in mask.nonzero().flatten().tolist():
            row = rows[position]
            if not row:
                raise ValueError(
                    f"Teacher request {request.request_id}: missing scores at position {position}"
                )
            if full:
                selected = range(vocab)
            elif request.selected_token_ids is not None:
                selected = request.selected_token_ids[position]
            elif request.topk is None:
                selected = [request.input_ids[position]]
            else:
                selected = sorted(
                    (i for i in row if 0 <= i < vocab),
                    key=row.__getitem__,
                    reverse=True,
                )[:width]
            if len(selected) != width or any(i not in row for i in selected):
                raise ValueError(
                    f"Teacher request {request.request_id}: expected {width} requested scores at position {position}"
                )
            scores[position] = torch.tensor(
                [row[i] for i in selected], dtype=torch.float32
            )
            if ids is not None:
                ids[position] = torch.as_tensor(selected, dtype=torch.long)
            if padding is not None:
                tail = range(vocab, self.info.vocab_size)
                if any(i not in row for i in tail):
                    raise ValueError(
                        f"Teacher request {request.request_id}: missing full-head scores at position {position}"
                    )
                if tail:
                    padding[position] = torch.tensor(
                        [row[i] for i in tail], dtype=torch.float32
                    ).logsumexp(0)
        result = TeacherTargets(
            request.request_id,
            request.teacher_key,
            self.info.model_fingerprint,
            request.target_format,
            request.student_policy_version,
            ids,
            scores,
            mask,
            teacher_padding_logprob=padding,
        )
        result.validate(request, vocab, self.info.vocab_size)
        return result

    @abstractmethod
    async def initialize(self) -> TeacherModelInfo:
        """Start the engine and return its immutable identity."""

    @abstractmethod
    async def score(self, request: TeacherScoreRequest) -> TeacherTargets:
        """Score existing tokens under their original prefixes."""

    @abstractmethod
    async def close(self) -> None:
        """Idempotently release engine resources."""
