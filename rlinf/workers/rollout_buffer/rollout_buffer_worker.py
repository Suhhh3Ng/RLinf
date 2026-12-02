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

import asyncio
import math
import os
import time
from collections import Counter, deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import Any, Optional

import torch
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from torch.utils.data import Dataset, RandomSampler, SequentialSampler, Subset
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.algorithms.distillation.config import (
    build_distillation_plan,
    build_token_batch_config,
    is_token_batch_enabled,
)
from rlinf.data.schema.reasoning_requests import build_rollout_requests_from_batch
from rlinf.data.schema.reasoning_results import (
    DiscardedGroup,
    DynamicRolloutResult,
    GroupCompleted,
    GroupDelivery,
    GroupMetadata,
    RolloutBatchShard,
    StreamedTurnResult,
)
from rlinf.scheduler import Channel, Worker
from rlinf.utils.data_iter_utils import get_seqlen_balanced_partitions
from rlinf.utils.down_sampling import rewards_all_equal
from rlinf.utils.runner_utils import local_mkdir_safe
from rlinf.workers.rollout.session_server.payload import payload_channel_for


class _RolloutRandomSampler(RandomSampler):
    def __init__(self, dataset: Dataset, seed: int):
        generator = torch.Generator().manual_seed(seed)
        super().__init__(dataset, generator=generator)
        self.epoch_start_rng_state = generator.get_state()

    def __iter__(self) -> Iterator[int]:
        # Prefetch can start the permutation during either iter(loader) or state_dict().
        self.epoch_start_rng_state = self.generator.get_state()
        yield from super().__iter__()


def _partition_dataset_by_teacher(
    train_dataset: Dataset, teacher_keys: tuple[str, ...], route_field: str
) -> dict[str, Subset]:
    indices = {key: [] for key in teacher_keys}
    if len(teacher_keys) == 1:
        indices[teacher_keys[0]] = range(len(train_dataset))
    else:
        route_metadata = getattr(train_dataset, "route_metadata", None)
        for idx in range(len(train_dataset)):
            meta = (
                route_metadata(idx)
                if route_metadata is not None
                else train_dataset[idx].meta
            )
            key = meta.get(route_field) if isinstance(meta, Mapping) else None
            if not isinstance(key, str) or key not in indices:
                raise ValueError(
                    f"Dataset sample {idx} must route via {route_field!r} "
                    f"to one of {teacher_keys}, found {key!r}."
                )
            indices[key].append(idx)
    for key, subset_indices in indices.items():
        if not subset_indices:
            raise ValueError(
                f"Expected at least one sample for Teacher {key!r}, found 0."
            )
    return {key: Subset(train_dataset, ids) for key, ids in indices.items()}


def _validate_teacher_targets(result: DynamicRolloutResult) -> None:
    if result.num_sequence and (
        result.teacher_targets is None
        or len(result.teacher_targets) != result.num_sequence
        or any(target is None for target in result.teacher_targets)
    ):
        raise ValueError(
            "Async OPD requires a scored Teacher target for every retained turn"
        )


def _validate_sampling_version(
    result: DynamicRolloutResult, metadata: GroupMetadata, max_staleness: int | None
) -> None:
    if (
        result.num_sequence
        and max_staleness is not None
        and metadata.earliest_version is None
    ):
        raise ValueError(
            "Async OPD age filtering requires the sampling version of every group"
        )


def _is_stale(
    metadata: GroupMetadata, version: int | None, max_staleness: int | None
) -> bool:
    return (
        max_staleness is not None
        and metadata.earliest_version is not None
        and version is not None
        and version - metadata.earliest_version > max_staleness
    )


@dataclass
class _TeacherBufferState:
    dataloader: StatefulDataLoader
    ema_tokens_per_group: float
    ready_queue: deque[tuple[int, GroupMetadata, DynamicRolloutResult]] = field(
        default_factory=deque
    )
    queued_groups: Counter[int] = field(default_factory=Counter)
    buffered_tokens: int = 0
    training_tokens: int = 0
    active_group_emitted_tokens: dict[int, int] = field(default_factory=dict)
    credit_tokens: int = 0
    num_samples_fetched: int = 0
    step_released_tokens: int = 0
    step_released_groups: int = 0
    step_split_count: int = 0


class RolloutBuffer:
    """Own rollout admission budgets, ready queues, and release decisions.

    Admission and receive share the worker's event loop. A prompt holds
    an inflight slot from issue until completion or discard. Group batching
    uses the shared group capacity. Token batching uses per-Teacher token
    budgets and can release scored turns while their episodes are still active.
    """

    def __init__(
        self, cfg: DictConfig, train_dataset: Dataset, actor_dp_size: int | None = None
    ) -> None:
        if actor_dp_size is None:
            if is_token_batch_enabled(cfg):
                raise ValueError(
                    "Token-batch mode requires an explicit actor_dp_size >= 1, got None."
                )
            actor_dp_size = 1
        self.distillation_plan = build_distillation_plan(cfg)
        self.token_batch_cfg = build_token_batch_config(
            cfg, self.distillation_plan, actor_dp_size
        )
        self.actor_dp_size = actor_dp_size
        self.ready_order: dict[int, str] = {}
        self.training_groups = 0
        if self.token_batch_cfg.enabled:
            self.max_inflight_groups = self.token_batch_cfg.max_inflight_groups
        else:
            self.rollout_batch_size = cfg.data.rollout_batch_size
            self.max_inflight_groups = cfg.rollout_buffer.max_inflight_groups
            self.max_buffered_groups = cfg.rollout_buffer.max_buffered_groups
        self.teacher_states: dict[str, _TeacherBufferState] = {}
        self.group_teachers: dict[int, str] = {}
        self._token_drops_since_release: set[int] = set()
        # Per-task state, keyed by task name; a task's dict is created at
        # its first issued group.
        self.tasks: dict[str, dict[str, Any]] = {}
        # Task name of every issued but not-yet-released group, so a
        # result, discard, or release finds the owning task without
        # trusting the producer's task stamp.
        self.group_tasks: dict[int, str] = {}
        # Counters drained by get_step_metrics(); the gauges (buffer
        # size, in-flight count) are read live when it is called.
        self._step_issued_groups = 0
        self._step_dropped_groups = 0
        self._step_dropped_by_reason: dict[str, int] = {}
        self._step_admission_wait: dict[str, float] = {
            "buffer_full": 0.0,
            "inflight_limit": 0.0,
        }
        # The wait currently in progress (start time and block reason),
        # None while admission is not suspended. get_step_metrics charges
        # it up to the read so a wait spanning several windows lands in
        # each of them instead of entirely in the one where it ended.
        self._ongoing_wait_start: Optional[float] = None
        self._ongoing_wait_reason: Optional[str] = None
        self._step_batch_issue_versions = 0
        self._step_batch_oldest_issue_version_ratio = 0.0
        self._metrics_window_start = time.monotonic()
        self._admission_event = asyncio.Event()
        self._admission_event.set()
        # Weight version each rollout instance has loaded; None before
        # the first sync. Release-time staleness checks run against the
        # minimum; admission does not depend on it.
        self.loaded_versions: Optional[dict[int, int]] = None
        # Dataset samples this process has taken from the dataloader,
        # whether issued yet or not. A resume-relevant quantity, so it is
        # a process-local counter rather than dataloader state.
        self.num_samples_fetched = 0
        # Version of the release request waiting for a full batch.
        self.pending_release_version: Optional[int] = None
        self.next_group_id = 0
        if self.token_batch_cfg.enabled:
            self.route_field = OmegaConf.select(
                cfg, "distillation.teacher_key", default="data_source"
            )
            self._build_teacher_dataloaders(cfg, train_dataset)
        else:
            self._build_dataloader(cfg, train_dataset)

    def _task(self, task_name: Optional[str]) -> dict[str, Any]:
        """The per-task state dict, created at the task's first issued
        group. A None key appears only when the buffer is constructed
        directly without the config validation (tests); async training
        requires a task name.
        """
        return self.tasks.setdefault(
            task_name,
            {
                # Query groups issued so far.
                "num_issued_groups": 0,
                # Groups dropped before training, by reason; both the
                # running totals and the counts since the last release.
                "num_dropped_groups": {},
                # Finished groups, whether later released or discarded.
                "num_finished_groups": 0,
                # Finished groups awaiting a release, keyed by group id
                # and held as (metadata, result): decisions read the
                # metadata, the release forwards the result untouched —
                # None with the session server, where the payload sits
                # in its channel behind the metadata's payload ref.
                "buffer": {},
                # Loaded version at issue time of every not-yet-released
                # group.
                "issue_versions": {},
                # Dataset sample index of each issued group, recorded at
                # issue time so a discard can count how often its prompt
                # was dropped.
                "group_sample_indices": {},
                # Dataset sample indices dropped twice or more so far.
                "repeatedly_dropped_samples": set(),
                # Drop counts per dataset sample index (kept while > 0).
                "sample_drop_counts": {},
                # Drops since the last release, by reason.
                "drops_since_release": {},
            },
        )

    def _build_dataloader(self, cfg: DictConfig, train_dataset: Dataset):
        """Create the dataloader behind the buffer.

        One loader batch contains one update's worth of prompt groups.
        """
        from rlinf.data.datasets.reasoning import collate_fn

        if cfg.data.shuffle:
            sampler = _RolloutRandomSampler(train_dataset, cfg.data.get("seed", 1))
        else:
            sampler = SequentialSampler(data_source=train_dataset)

        self.dataloader = StatefulDataLoader(
            dataset=train_dataset,
            batch_size=self.rollout_batch_size,
            num_workers=cfg.data.num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )
        assert len(self.dataloader) >= 1, "Train dataloader is empty!"

    def _build_teacher_dataloaders(
        self, cfg: DictConfig, train_dataset: Dataset
    ) -> None:
        from rlinf.data.datasets.reasoning import collate_fn

        subsets = _partition_dataset_by_teacher(
            train_dataset, self.distillation_plan.teacher_keys, self.route_field
        )
        for offset, (key, subset) in enumerate(subsets.items()):
            sampler = (
                _RolloutRandomSampler(subset, cfg.data.get("seed", 1) + offset)
                if cfg.data.shuffle
                else SequentialSampler(subset)
            )
            self.teacher_states[key] = _TeacherBufferState(
                dataloader=StatefulDataLoader(
                    dataset=subset,
                    batch_size=1,
                    num_workers=cfg.data.num_workers,
                    drop_last=False,
                    collate_fn=collate_fn,
                    sampler=sampler,
                ),
                ema_tokens_per_group=float(
                    self.token_batch_cfg.initial_tokens_per_group
                ),
            )

    def set_loaded_versions(self, versions: dict[int, int]):
        """Record the version each rollout instance has loaded.

        Used by release-time staleness checks and the loaded-version
        metrics; admission does not depend on the loaded versions.
        """
        if self.token_batch_cfg.enabled:
            previous = self.min_loaded_version()
            if previous is None or min(versions.values()) > previous:
                self.finish_skipped_batch()
        elif (
            self.training_groups and min(versions.values()) > self._min_loaded_version()
        ):
            self.finish_skipped_batch()
        self.loaded_versions = dict(versions)

    def _min_loaded_version(self) -> int:
        return min(self.loaded_versions.values())

    def min_loaded_version(self) -> Optional[int]:
        """The smallest version any rollout instance has loaded."""
        return self._min_loaded_version() if self.loaded_versions else None

    def _inflight_group_limit(self) -> int:
        """In-flight groups the rollout capacity allows right now.

        Returns the configured `max_inflight_groups` unchanged; a future
        per-task generate-occupancy estimate would adjust this per task,
        which is why admission and metrics both read it through here.
        """
        return self.max_inflight_groups

    def inflight_groups(self) -> int:
        """Issued groups whose results have not come back yet."""
        if self.token_batch_cfg.enabled:
            return sum(
                len(state.active_group_emitted_tokens)
                for state in self.teacher_states.values()
            )
        return sum(
            task["num_issued_groups"] - task["num_finished_groups"]
            for task in self.tasks.values()
        )

    def _buffered_groups(self) -> int:
        if self.token_batch_cfg.enabled:
            return sum(
                len(state.queued_groups) for state in self.teacher_states.values()
            )
        return sum(len(task["buffer"]) for task in self.tasks.values())

    def _est_inflight_tokens(self, state: _TeacherBufferState) -> float:
        estimate = (
            self.token_batch_cfg.inflight_estimate_factor * state.ema_tokens_per_group
        )
        return sum(
            (
                max(0.0, estimate - emitted)
                for emitted in state.active_group_emitted_tokens.values()
            ),
            0.0,
        )

    def _teacher_floor(self, target: int) -> int:
        return max(1, math.floor(target * self.token_batch_cfg.min_teacher_ratio_scale))

    def _teacher_credit_limit(self, target: int) -> int:
        return round(target * self.token_batch_cfg.max_credit_ratio)

    def _effective_target_tokens(self, key: str) -> int:
        cfg = self.token_batch_cfg
        target = cfg.target_tokens_by_teacher[key]
        if cfg.min_teacher_ratio_scale == 1.0 or not cfg.rebalance_credit:
            return target
        desired = target + self.teacher_states[key].credit_tokens
        return max(
            self._teacher_floor(target),
            min(desired, target + self._teacher_credit_limit(target)),
        )

    def _token_admission_teacher(self) -> str | None:
        cfg = self.token_batch_cfg
        fill_ratios = {}
        for key, state in self.teacher_states.items():
            inflight = len(state.active_group_emitted_tokens)
            if inflight >= cfg.max_inflight_groups_by_teacher[key]:
                continue
            supplied = state.buffered_tokens + self._est_inflight_tokens(state)
            if (
                inflight == 0
                and state.buffered_tokens < self._effective_target_tokens(key)
            ) or state.training_tokens + supplied < cfg.max_buffered_tokens_by_teacher[
                key
            ]:
                fill_ratios[key] = supplied / cfg.target_tokens_by_teacher[key]
        return min(fill_ratios, key=fill_ratios.__getitem__, default=None)

    def _admission_block_reason(self) -> Optional[str]:
        """Why admission is blocked right now, or None when it is not.

        Checked again after every wake-up: a wake does not imply a slot
        freed. Reports the in-flight limit first so a caller blocked by
        both learns the capacity reason. The second condition counts
        in-flight groups too: they enter the buffer on completion, so
        `buffer_full` means the buffer would be full once every in-flight
        group finishes.
        """
        if self.inflight_groups() >= self._inflight_group_limit():
            return "inflight_limit"
        if self.training_groups + self.inflight_groups() + self._buffered_groups() >= (
            self.max_buffered_groups
        ):
            return "buffer_full"
        return None

    async def wait_for_admission_slot(self) -> str | None:
        """Wait for capacity and return the selected Teacher in token mode.

        The blocked time is charged per reason to the current metrics
        window only: a wake-up accrues now − max(wait_start,
        window_start), and a wait still running when get_step_metrics is
        called is charged up to that read by get_step_metrics itself, so
        no window ever reports more wait than it lasted.
        """
        while True:
            if self.token_batch_cfg.enabled:
                if self.inflight_groups() >= self._inflight_group_limit():
                    reason = "inflight_limit"
                else:
                    teacher = self._token_admission_teacher()
                    if teacher is not None:
                        return teacher
                    reason = "buffer_full"
            else:
                reason = self._admission_block_reason()
                if reason is None:
                    return None
            self._admission_event.clear()
            wait_start = time.monotonic()
            self._ongoing_wait_start = wait_start
            self._ongoing_wait_reason = reason
            await self._admission_event.wait()
            now = time.monotonic()
            self._ongoing_wait_start = None
            self._ongoing_wait_reason = None
            self._step_admission_wait[reason] += now - max(
                wait_start, self._metrics_window_start
            )

    def issue_group(
        self,
        sample_idx: int,
        task_name: Optional[str],
        group_id: Optional[int] = None,
        *,
        teacher_key: str | None = None,
    ) -> tuple[int, Optional[int]]:
        """Reserve the next group id and its issue-time loaded version.

        The issued count is incremented here, before the caller awaits
        the prompt onto the dataloader channel: the slot is taken even
        while the prompt is still queued.
        """
        if self.token_batch_cfg.enabled and teacher_key not in self.teacher_states:
            raise ValueError(
                f"Expected Teacher key in {tuple(self.teacher_states)}, found {teacher_key!r}."
            )
        if group_id is None:
            group_id = self.next_group_id
            self.next_group_id += 1
        task = self._task(task_name)
        task["num_issued_groups"] += 1
        self.group_tasks[group_id] = task_name
        if self.token_batch_cfg.enabled:
            self.group_teachers[group_id] = teacher_key
            state = self.teacher_states[teacher_key]
            state.active_group_emitted_tokens[group_id] = 0
        self._step_issued_groups += 1
        task["group_sample_indices"][group_id] = sample_idx
        issue_version = self._min_loaded_version() if self.loaded_versions else None
        if issue_version is not None:
            task["issue_versions"][group_id] = issue_version
        return group_id, issue_version

    def record_result(self, result: Any, metadata: GroupMetadata) -> int:
        """Buffer one finished group and return its group id.

        `metadata` is the decision view of `result`, computed by the
        caller at receive time; with the session server only the
        metadata travels here and `result` is None. A group id that is
        unknown or None is a producer bug and raises.
        """
        group_id = metadata.group_id
        if group_id is None:
            raise ValueError(
                "RolloutBuffer got a result without a group id. Merged or "
                "split results span several groups and cannot be buffered; "
                "only single-group results from the agent loop are routable."
            )
        try:
            task_name = self.group_tasks.pop(group_id)
        except KeyError:
            raise ValueError(
                f"RolloutBuffer got a result for unknown group id "
                f"{group_id}: the group was never issued here or has "
                "already returned. This is a producer bug."
            ) from None
        task = self._task(task_name)
        task["buffer"][group_id] = (metadata, result)
        if self.distillation_plan.separate_async:
            self.ready_order[group_id] = task_name
        task["num_finished_groups"] += 1
        self._admission_event.set()
        return group_id

    def _state_for_group(self, group_id: int) -> _TeacherBufferState:
        try:
            return self.teacher_states[self.group_teachers[group_id]]
        except KeyError:
            raise ValueError(
                f"RolloutBuffer received a message for unknown group id {group_id}. "
                "Expected an active group issued by this buffer."
            ) from None

    def _record_turn(
        self,
        group_id: int,
        result: DynamicRolloutResult,
        max_staleness: int | None,
        max_dropped: int,
    ) -> None:
        state = self._state_for_group(group_id)
        _validate_teacher_targets(result)
        metadata = result.group_metadata()
        _validate_sampling_version(result, metadata, max_staleness)
        tokens = result.total_valid_tokens()
        if not tokens:
            return
        teacher_key = result.teacher_key()
        expected_key = self.group_teachers[group_id]
        if teacher_key is not None and teacher_key != expected_key:
            raise ValueError(
                f"Group {group_id} expected Teacher {expected_key!r}, found {teacher_key!r}."
            )
        task_name = self.group_tasks[group_id]
        state.active_group_emitted_tokens[group_id] += tokens
        self._admission_event.set()
        if _is_stale(metadata, self.min_loaded_version(), max_staleness):
            self._record_token_drop(group_id, task_name, "stale", max_dropped)
            return
        metadata = replace(metadata, task_name=task_name)
        state.ready_queue.append((group_id, metadata, result))
        state.queued_groups[group_id] += 1
        state.buffered_tokens += tokens

    def _forget_finished_token_group(
        self, state: _TeacherBufferState, group_id: int, task_name: str | None
    ) -> None:
        if (
            group_id not in state.active_group_emitted_tokens
            and group_id not in state.queued_groups
        ):
            task = self._task(task_name)
            task["issue_versions"].pop(group_id, None)
            task["group_sample_indices"].pop(group_id, None)

    def _finish_token_group(
        self, group_id: int, *, max_dropped: int, discarded: bool = False
    ) -> None:
        state = self._state_for_group(group_id)
        task_name = self.group_tasks.pop(group_id)
        del self.group_teachers[group_id]
        emitted = state.active_group_emitted_tokens.pop(group_id)
        self._task(task_name)["num_finished_groups"] += 1
        if not discarded and emitted:
            cfg = self.token_batch_cfg
            state.ema_tokens_per_group = max(
                cfg.min_tokens_per_group_estimate,
                (1 - cfg.ema_alpha) * state.ema_tokens_per_group
                + cfg.ema_alpha * emitted,
            )
        try:
            if not discarded and emitted == 0:
                self._record_token_drop(
                    group_id, task_name, "empty_tokens", max_dropped
                )
        finally:
            self._forget_finished_token_group(state, group_id, task_name)
            self._admission_event.set()

    def _record_token_drop(
        self, group_id: int, task_name: str | None, reason: str, max_dropped: int
    ) -> None:
        # Several stale turns can belong to the same group in one release window.
        if group_id not in self._token_drops_since_release:
            self._token_drops_since_release.add(group_id)
            task = self._task(task_name)
            self._count_drop(
                task, reason, max_dropped, task["group_sample_indices"].get(group_id)
            )

    def _remove_token_queue_entry(
        self, state: _TeacherBufferState, group_id: int, metadata: GroupMetadata
    ) -> None:
        state.queued_groups[group_id] -= 1
        if not state.queued_groups[group_id]:
            del state.queued_groups[group_id]
            self._forget_finished_token_group(state, group_id, metadata.task_name)

    def _prune_stale_turns(
        self, version: int, max_staleness: int, max_dropped: int
    ) -> None:
        for state in self.teacher_states.values():
            queue = state.ready_queue
            retained = deque()
            pruned = False
            try:
                while queue:
                    entry = queue.popleft()
                    group_id, metadata, result = entry
                    if not _is_stale(metadata, version, max_staleness):
                        retained.append(entry)
                        continue
                    pruned = True
                    state.buffered_tokens -= result.total_valid_tokens()
                    try:
                        self._record_token_drop(
                            group_id, metadata.task_name, "stale", max_dropped
                        )
                    finally:
                        self._remove_token_queue_entry(state, group_id, metadata)
            finally:
                retained.extend(queue)
                state.ready_queue = retained
                if pruned:
                    self._admission_event.set()

    def drop_group(
        self,
        group_id: int,
        reason: str,
        max_dropped: int,
        already_buffered: bool,
        task_name: Optional[str] = None,
    ):
        """Drop one finished group: return its admission capacity and count it.

        The dropped group's data is released, never re-issued; its prompt
        comes around again in a later epoch. `already_buffered` marks a
        drop decided at release time, after `record_result` already
        counted the group as finished; that caller knows the owning task
        and passes it, while a receive-time drop looks it up from the
        issue record. Raises once the drops since the last release
        exceed `max_dropped`, which ends the resident method and the
        job.

        In token mode a discard closes the active episode and removes
        its queued turns.
        """
        if self.token_batch_cfg.enabled:
            state = self._state_for_group(group_id)
            try:
                self._record_token_drop(
                    group_id, self.group_tasks[group_id], reason, max_dropped
                )
            finally:
                if group_id in state.queued_groups:
                    retained = deque()
                    for queued_id, metadata, result in state.ready_queue:
                        if queued_id == group_id:
                            state.buffered_tokens -= result.total_valid_tokens()
                            self._remove_token_queue_entry(state, group_id, metadata)
                        else:
                            retained.append((queued_id, metadata, result))
                    state.ready_queue = retained
                self._finish_token_group(
                    group_id, max_dropped=max_dropped, discarded=True
                )
            return
        if not already_buffered:
            try:
                task_name = self.group_tasks.pop(group_id)
            except KeyError:
                raise ValueError(
                    f"RolloutBuffer got a discard for unknown group id "
                    f"{group_id}: the group was never issued here or has "
                    "already returned. This is a producer bug."
                ) from None
        task = self._task(task_name)
        if already_buffered:
            task["buffer"].pop(group_id, None)
            self.ready_order.pop(group_id, None)
        else:
            task["num_finished_groups"] += 1
        task["issue_versions"].pop(group_id, None)
        sample_idx = task["group_sample_indices"].pop(group_id, None)
        self._count_drop(task, reason, max_dropped, sample_idx)

    def _count_drop(
        self,
        task: dict[str, Any],
        reason: str,
        max_dropped: int,
        sample_idx: int | None,
    ) -> None:
        num_dropped = task["num_dropped_groups"]
        num_dropped[reason] = num_dropped.get(reason, 0) + 1
        drops = task["drops_since_release"]
        drops[reason] = drops.get(reason, 0) + 1
        self._step_dropped_groups += 1
        self._step_dropped_by_reason[reason] = (
            self._step_dropped_by_reason.get(reason, 0) + 1
        )
        if sample_idx is not None:
            counts = task["sample_drop_counts"]
            count = counts.get(sample_idx, 0) + 1
            counts[sample_idx] = count
            if count >= 2:
                task["repeatedly_dropped_samples"].add(sample_idx)
        self._admission_event.set()
        total_dropped = sum(drops.values())
        if total_dropped > max_dropped:
            counts = ", ".join(
                f"{reason}: {count}" for reason, count in sorted(drops.items())
            )
            raise RuntimeError(
                f"RolloutBuffer dropped {total_dropped} groups since the "
                f"last release, over the limit of {max_dropped} "
                f"({counts})."
            )

    def can_release(self) -> bool:
        """Return whether the ready queues can fill a training batch."""
        cfg = self.token_batch_cfg
        if not cfg.enabled:
            return self._buffered_groups() >= self.rollout_batch_size
        targets = cfg.target_tokens_by_teacher
        if cfg.min_teacher_ratio_scale == 1.0:
            return all(
                self.teacher_states[key].buffered_tokens >= target
                for key, target in targets.items()
            )
        return sum(
            state.buffered_tokens for state in self.teacher_states.values()
        ) >= cfg.target_tokens and all(
            self.teacher_states[key].buffered_tokens >= self._teacher_floor(target)
            for key, target in targets.items()
        )

    def _token_release_allocations(self) -> dict[str, int]:
        cfg = self.token_batch_cfg
        targets = cfg.target_tokens_by_teacher
        if cfg.min_teacher_ratio_scale == 1.0:
            return dict(targets)

        allocations = {
            key: min(self._effective_target_tokens(key), state.buffered_tokens)
            for key, state in self.teacher_states.items()
        }
        remaining = cfg.target_tokens - sum(allocations.values())
        if not remaining:
            return allocations
        keys_by_credit = sorted(
            targets,
            key=lambda key: self.teacher_states[key].credit_tokens,
            reverse=remaining > 0,
        )
        for key in keys_by_credit:
            state = self.teacher_states[key]
            if remaining > 0:
                delta = min(remaining, state.buffered_tokens - allocations[key])
            else:
                # Credit caps and floors can leave the desired allocations over budget.
                delta = max(
                    remaining, self._teacher_floor(targets[key]) - allocations[key]
                )
            allocations[key] += delta
            remaining -= delta
            if not remaining:
                break
        return allocations

    def _release_token_batch(self) -> list[RolloutBatchShard]:
        if any(state.training_tokens for state in self.teacher_states.values()):
            raise RuntimeError(
                "Async OPD must finish the previous update before releasing another batch"
            )
        cfg = self.token_batch_cfg
        released = []
        issue_versions = []
        for key, quota in self._token_release_allocations().items():
            state = self.teacher_states[key]
            remaining = quota
            released_groups = set()
            while remaining:
                group_id, metadata, result = state.ready_queue.popleft()
                if group_id not in released_groups:
                    released_groups.add(group_id)
                    issue_versions.append(
                        self._task(metadata.task_name)["issue_versions"].get(group_id)
                    )
                tokens = result.total_valid_tokens()
                if tokens > remaining:
                    head, tail = result.split_by_valid_tokens(remaining)
                    tail_metadata = replace(
                        tail.group_metadata(), task_name=metadata.task_name
                    )
                    state.ready_queue.appendleft((group_id, tail_metadata, tail))
                    state.step_split_count += 1
                    released.append(head)
                    break
                released.append(result)
                remaining -= tokens
                self._remove_token_queue_entry(state, group_id, metadata)
            state.buffered_tokens -= quota
            state.training_tokens = quota
            state.step_released_tokens += quota
            state.step_released_groups += len(released_groups)
            if cfg.min_teacher_ratio_scale < 1.0 and cfg.rebalance_credit:
                target = cfg.target_tokens_by_teacher[key]
                limit = self._teacher_credit_limit(target)
                state.credit_tokens = max(
                    -limit, min(limit, state.credit_tokens + target - quota)
                )
        self._token_drops_since_release.clear()
        self._record_release_metrics(issue_versions)

        coalesced = DynamicRolloutResult.coalesce_by_group(released)
        if len(coalesced) < self.actor_dp_size:
            tokens = [result.total_valid_tokens() for result in coalesced]
            while len(coalesced) < self.actor_dp_size:
                index = max(range(len(tokens)), key=tokens.__getitem__)
                count = tokens[index]
                head_tokens = count // 2
                head, tail = coalesced[index].split_by_valid_tokens(head_tokens)
                coalesced[index : index + 1] = [head, tail]
                tokens[index : index + 1] = [head_tokens, count - head_tokens]
        costs = [sum(map(len, result.input_ids)) for result in coalesced]
        partitions = get_seqlen_balanced_partitions(
            costs, k_partitions=self.actor_dp_size, equal_size=False
        )
        return [
            RolloutBatchShard(results=[coalesced[i] for i in indices])
            for indices in partitions
        ]

    def stale_group_ids(
        self, task: dict[str, Any], version: int, max_staleness: int
    ) -> list[int]:
        """Buffered groups too stale for the training version `version`.

        A group is too stale when `version - earliest generate version`
        exceeds `max_staleness`. The check runs here, at release time in
        the RolloutBufferWorker, rather than in the actor: dropping here
        returns the admission capacity so a replacement group is issued
        while the actor still trains.
        """
        stale = []
        for group_id, (metadata, _) in task["buffer"].items():
            earliest = metadata.earliest_version
            if earliest is not None and version - earliest > max_staleness:
                stale.append(group_id)
        return stale

    def release_groups(self) -> list[tuple[GroupMetadata, Any]]:
        """Take the oldest `rollout_batch_size` groups out of the buffer.

        Also clears the drops-since-release window of every task: the
        caller counts drops between consecutive releases.
        """
        if self.distillation_plan.separate_async:
            if self.training_groups:
                raise RuntimeError(
                    "Async OPD must finish the previous update before releasing another batch"
                )
            buffered = list(islice(self.ready_order.items(), self.rollout_batch_size))
            for group_id, _ in buffered:
                del self.ready_order[group_id]
            # AsyncOPD holds admission permits through training and weight publication.
            self.training_groups = len(buffered)
        else:
            buffered = sorted(
                (group_id, task_name)
                for task_name, task in self.tasks.items()
                for group_id in task["buffer"]
            )[: self.rollout_batch_size]
        entries = []
        issue_versions = []
        for group_id, task_name in buffered:
            task = self.tasks[task_name]
            entries.append(task["buffer"].pop(group_id))
            task["group_sample_indices"].pop(group_id, None)
            issue_versions.append(task["issue_versions"].pop(group_id, None))
        self._record_release_metrics(issue_versions)
        return entries

    def _record_release_metrics(self, issue_versions: list[int | None]) -> None:
        known = [version for version in issue_versions if version is not None]
        if known:
            self._step_batch_issue_versions = len(set(known))
            self._step_batch_oldest_issue_version_ratio = known.count(min(known)) / len(
                known
            )
        for task in self.tasks.values():
            task["drops_since_release"] = {}
        # Handing groups to the actor freed buffer capacity; admission
        # may issue replacements while the actor trains.
        self._admission_event.set()

    def finish_skipped_batch(self) -> None:
        """Return the admission capacity held by a skipped batch."""
        if self.token_batch_cfg.enabled:
            for state in self.teacher_states.values():
                state.training_tokens = 0
            self._admission_event.set()
        elif self.training_groups:
            self.training_groups = 0
            self._admission_event.set()

    def get_step_metrics(self) -> dict:
        """Drain the per-step counters and read the gauges.

        Called once per training step; the window between calls is the
        step duration the admission-wait ratios are taken against. A
        wait still in progress is charged up to this read (the next
        window then accrues from here), so a long wait spanning several
        steps lands in each of them and no ratio exceeds 1.
        """
        now = time.monotonic()
        if self._ongoing_wait_start is not None:
            self._step_admission_wait[self._ongoing_wait_reason] += now - max(
                self._ongoing_wait_start, self._metrics_window_start
            )
            self._ongoing_wait_start = now
        window = now - self._metrics_window_start
        metrics = {
            "size": self._buffered_groups(),
            "issued_groups": self._step_issued_groups,
            "dropped_groups": self._step_dropped_groups,
            "inflight_groups": self.inflight_groups(),
            "inflight_group_limit": self._inflight_group_limit(),
            "batch_issue_versions": self._step_batch_issue_versions,
            "batch_oldest_issue_version_ratio": self._step_batch_oldest_issue_version_ratio,
            "admission_wait_buffer_full": (
                self._step_admission_wait["buffer_full"] / window if window > 0 else 0.0
            ),
            "admission_wait_inflight_limit": (
                self._step_admission_wait["inflight_limit"] / window
                if window > 0
                else 0.0
            ),
            "repeatedly_dropped_prompts": sum(
                len(task["repeatedly_dropped_samples"]) for task in self.tasks.values()
            ),
        }
        for reason, count in self._step_dropped_by_reason.items():
            metrics[f"dropped_{reason}"] = count
        for key, state in self.teacher_states.items():
            metrics.update(
                {
                    f"{key}/buffered_tokens": state.buffered_tokens,
                    f"{key}/inflight_groups": len(state.active_group_emitted_tokens),
                    f"{key}/est_inflight_tokens": self._est_inflight_tokens(state),
                    f"{key}/ema_tokens_per_group": state.ema_tokens_per_group,
                    f"{key}/released_tokens": state.step_released_tokens,
                    f"{key}/released_groups": state.step_released_groups,
                    f"{key}/split_count": state.step_split_count,
                    f"{key}/credit_tokens": state.credit_tokens,
                }
            )
            state.step_released_tokens = 0
            state.step_released_groups = 0
            state.step_split_count = 0
        self._step_issued_groups = 0
        self._step_dropped_groups = 0
        self._step_dropped_by_reason = {}
        self._step_admission_wait = {
            "buffer_full": 0.0,
            "inflight_limit": 0.0,
        }
        self._step_batch_issue_versions = 0
        self._step_batch_oldest_issue_version_ratio = 0.0
        self._metrics_window_start = now
        return metrics


class RolloutBufferWorker(Worker):
    """Runs on the driver's node.

    Two payload layouts reach this worker. Without the session server the
    finished `DynamicRolloutResult` passes through here on its way to the
    actor; with the session server only the group metadata travels here,
    the payload waits in its channel, and the release puts a
    `GroupDelivery` pointing at it on the actor's channel. The dataloader, the admission
    capacity and the buffer state live in this worker, so a checkpoint
    counts as complete only after its `data/data.pt` (written last)
    exists.
    """

    def __init__(
        self, cfg: DictConfig, train_dataset: Dataset, actor_dp_size: int | None = None
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.buffer = RolloutBuffer(cfg, train_dataset, actor_dp_size)
        down_sampling_cfg = cfg.algorithm.get("down_sampling", None) or {}
        down_sampling_config = down_sampling_cfg.get("down_sampling_config", None) or {}
        self.reject_equal_reward = bool(
            down_sampling_cfg.get("do_down_sampling", False)
            and down_sampling_config.get("reject_equal_reward", False)
        )
        self.max_actor_accept_staleness = OmegaConf.select(
            cfg, "agentloop.max_actor_accept_staleness", default=None
        )
        self.max_dropped_groups_per_step = (
            cfg.rollout_buffer.max_dropped_groups_per_step
        )
        # Agent task name stamped on every issued request; the buffer keys
        # its per-task state by it. Required in async training.
        self.task_name = OmegaConf.select(cfg, "agentloop.task_name", default=None)
        self._resident_task: Optional[asyncio.Task] = None
        self._data_iter = None
        self._teacher_data_iters: dict[str, Iterator] = {}
        self._rollout_channel: Optional[Channel] = None
        # Payload channels behind the metadata this worker buffers, set by
        # run_continuously; payloads are released through these.
        self._payload_channels: list[Channel] = []
        self._pending_fetch: Optional[asyncio.Future] = None
        self._dataloader_lock = asyncio.Lock()

    async def run_continuously(
        self,
        agent_output_channel: Channel,
        dataloader_channel: Channel,
        rollout_channel: Channel,
        payload_channels: Optional[list[Channel]] = None,
    ):
        """Admit prompts and buffer finished groups until `stop()`.

        Two coroutines: admission issues prompts from the dataloader onto
        `dataloader_channel` as the capacity allows; receive buffers
        results from `agent_output_channel` and dispatches a pending
        release onto `rollout_channel`. `payload_channels` back the
        metadata-only (session server) results; without them a payload
        ref cannot be resolved and a drop cannot release its payload. A
        failure of either ends this method; a stop cancels both and
        returns normally.
        """
        assert self._resident_task is None, "the resident method is already running."
        self._resident_task = asyncio.current_task()
        self._rollout_channel = rollout_channel
        self._payload_channels = list(payload_channels or [])
        run_admission = (
            self._run_token_admission
            if self.buffer.token_batch_cfg.enabled
            else self._run_admission
        )
        admission = asyncio.create_task(run_admission(dataloader_channel))
        receive = asyncio.create_task(
            self._run_receive(agent_output_channel, rollout_channel)
        )
        try:
            await asyncio.gather(admission, receive)
        except asyncio.CancelledError:
            # stop(): in-flight prompts are dropped, the run is ending.
            return
        finally:
            for task in (admission, receive):
                task.cancel()
            await asyncio.gather(admission, receive, return_exceptions=True)
            async with self._dataloader_lock:
                self._resident_task = None

    async def _next_batch(self) -> Any:
        """Advance the loader and its fetched count together, including at epoch end."""
        async with self._dataloader_lock:
            if self._data_iter is None:
                self._data_iter = iter(self.buffer.dataloader)
            batch = await asyncio.to_thread(next, self._data_iter, None)
            if batch is None:
                self._data_iter = iter(self.buffer.dataloader)
                batch = await asyncio.to_thread(next, self._data_iter, None)
            self.buffer.num_samples_fetched += len(batch["idx"])
            return batch

    async def _next_teacher_batch(self, teacher_key: str) -> dict[str, Any]:
        async with self._dataloader_lock:
            state = self.buffer.teacher_states[teacher_key]
            data_iter = self._teacher_data_iters.get(teacher_key)
            if data_iter is None:
                data_iter = iter(state.dataloader)
            batch = await asyncio.to_thread(next, data_iter, None)
            if batch is None:
                data_iter = iter(state.dataloader)
                batch = await asyncio.to_thread(next, data_iter)
            self._teacher_data_iters[teacher_key] = data_iter
            state.num_samples_fetched += len(batch["idx"])
            self.buffer.num_samples_fetched += len(batch["idx"])
            return batch

    async def _run_token_admission(self, dataloader_channel: Channel) -> None:
        buffer = self.buffer
        while True:
            # Only this coroutine issues groups. Receive can free slots during the fetch.
            key = await buffer.wait_for_admission_slot()
            batch = await asyncio.shield(self._next_teacher_batch(key))
            (request,) = build_rollout_requests_from_batch(
                batch,
                group_size=1,
                split_size=1,
                teacher_keys=buffer.distillation_plan.teacher_keys,
                route_field=buffer.route_field,
            )
            context = request.sample_contexts[0][0]
            if context.teacher_key != key:
                raise ValueError(
                    f"Teacher {key!r}'s dataloader returned a sample routed to {context.teacher_key!r}."
                )
            group_id, _ = buffer.issue_group(
                batch["idx"].item(),
                self.task_name,
                int(context.group_id, 16),
                teacher_key=key,
            )
            request.group_ids = [group_id]
            request.task_names = [self.task_name]
            await dataloader_channel.put(request, async_op=True).async_wait()

    async def _run_admission(self, dataloader_channel: Channel):
        while True:
            # Cancelling admission leaves the reader holding the lock until its I/O ends.
            batch = await asyncio.shield(self._next_batch())
            sample_indices = batch["idx"].tolist()
            # One request carries one group (one prompt): the agent loop
            # starts one task per request and groups complete
            # independently, so a finished group can be buffered as soon
            # as it alone is done.
            for request, sample_idx in zip(
                build_rollout_requests_from_batch(
                    batch,
                    group_size=self.cfg.algorithm.group_size,
                    split_size=len(batch["prompt"]),
                    teacher_keys=self.buffer.distillation_plan.teacher_keys,
                    route_field=OmegaConf.select(
                        self.cfg, "distillation.teacher_key", default="data_source"
                    ),
                ),
                sample_indices,
            ):
                await self.buffer.wait_for_admission_slot()
                # Use the same prompt-group identity for admission, Teacher scoring and release.
                contexts = request.sample_contexts
                group_id, _ = self.buffer.issue_group(
                    sample_idx,
                    self.task_name,
                    int(contexts[0][0].group_id, 16) if contexts else None,
                )
                request.group_ids = [group_id]
                request.task_names = [self.task_name]
                await dataloader_channel.put(request, async_op=True).async_wait()

    async def _run_receive(
        self, agent_output_channel: Channel, rollout_channel: Channel
    ):
        # Group filtering runs here rather than in RewardWorker so that a
        # dropped group returns its admission capacity and gets replaced.
        while True:
            result = await agent_output_channel.get(async_op=True).async_wait()
            if self.buffer.token_batch_cfg.enabled:
                self._receive_token_message(result)
                if (
                    self.buffer.pending_release_version is not None
                    and self.buffer.can_release()
                ):
                    await self._dispatch_release(rollout_channel)
                continue
            if isinstance(result, DiscardedGroup):
                # The session server already released (or never wrote) the
                # payload of a group it discarded, so this path must not.
                self.buffer.drop_group(
                    result.group_id,
                    result.reason,
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                )
                continue
            if isinstance(result, GroupMetadata):
                # With the session server: the payload waits in its channel
                # behind the metadata's ref; nothing of it passes through.
                metadata = result
                result = None
            else:
                if self.buffer.distillation_plan.enabled:
                    _validate_teacher_targets(result)
                metadata = result.group_metadata()
                if self.buffer.distillation_plan.separate_async:
                    _validate_sampling_version(
                        result, metadata, self.max_actor_accept_staleness
                    )
            if self.reject_equal_reward and rewards_all_equal(metadata.rewards):
                await self._release_payload(metadata)
                self.buffer.drop_group(
                    metadata.group_id,
                    "equal_reward",
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                )
                continue
            if _is_stale(
                metadata,
                self.buffer.min_loaded_version(),
                self.max_actor_accept_staleness,
            ):
                # First pass at receive time against the current loaded
                # version; release_batch re-checks against the version the
                # training batch actually runs under, which is the
                # authoritative one.
                await self._release_payload(metadata)
                self.buffer.drop_group(
                    metadata.group_id,
                    "stale",
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                )
                continue
            self.buffer.record_result(result, metadata)
            if (
                self.buffer.pending_release_version is not None
                and self.buffer.can_release()
            ):
                await self._dispatch_release(rollout_channel)

    def _receive_token_message(
        self,
        message: StreamedTurnResult
        | GroupCompleted
        | DiscardedGroup
        | DynamicRolloutResult,
    ) -> None:
        buffer = self.buffer
        if isinstance(message, GroupCompleted):
            buffer._finish_token_group(
                message.group_id, max_dropped=self.max_dropped_groups_per_step
            )
        elif isinstance(message, DiscardedGroup):
            buffer.drop_group(
                message.group_id,
                message.reason,
                self.max_dropped_groups_per_step,
                already_buffered=False,
            )
        elif isinstance(message, (DynamicRolloutResult, StreamedTurnResult)):
            group_id = message.group_id
            result = (
                message.result if isinstance(message, StreamedTurnResult) else message
            )
            if group_id is None:
                raise ValueError(
                    "RolloutBuffer received a token-batch result without a group id."
                )
            if result.group_id is None:
                result = replace(result, group_id=group_id)
            elif result.group_id != group_id:
                raise ValueError(
                    f"Streamed turn for group {group_id} contains a result for group {result.group_id}."
                )
            buffer._record_turn(
                group_id,
                result,
                self.max_actor_accept_staleness,
                self.max_dropped_groups_per_step,
            )
            if isinstance(message, DynamicRolloutResult):
                buffer._finish_token_group(
                    group_id, max_dropped=self.max_dropped_groups_per_step
                )
        else:
            raise ValueError(
                f"Unexpected token-batch message type {type(message).__name__}."
            )

    async def _dispatch_release(self, rollout_channel: Channel):
        version = self.buffer.pending_release_version
        self.buffer.pending_release_version = None
        if self.buffer.token_batch_cfg.enabled:
            if self.max_actor_accept_staleness is not None:
                self.buffer._prune_stale_turns(
                    version,
                    self.max_actor_accept_staleness,
                    self.max_dropped_groups_per_step,
                )
            if not self.buffer.can_release():
                self.buffer.pending_release_version = version
                return
            for shard in self.buffer._release_token_batch():
                await rollout_channel.put(shard, async_op=True).async_wait()
            return
        if self.max_actor_accept_staleness is not None:
            # Release-time check against the version the training batch
            # actually runs under; the receive-time check only prunes
            # early. The check runs here, not in the actor: dropping here
            # returns the admission capacity so a replacement is issued
            # while the actor still trains.
            for task_name, task in list(self.buffer.tasks.items()):
                for group_id in self.buffer.stale_group_ids(
                    task, version, self.max_actor_accept_staleness
                ):
                    # Read the entry before drop_group pops it: the
                    # payload ref is what tells where to release.
                    metadata = task["buffer"][group_id][0]
                    await self._release_payload(metadata)
                    self.buffer.drop_group(
                        group_id,
                        "stale",
                        self.max_dropped_groups_per_step,
                        already_buffered=True,
                        task_name=task_name,
                    )
        if not self.buffer.can_release():
            # Stale drops emptied the batch; keep the request pending and
            # let the receive coroutine dispatch once replacements arrive.
            self.buffer.pending_release_version = version
            return
        for metadata, result in self.buffer.release_groups():
            if result is None:
                delivery = GroupDelivery(
                    group_id=metadata.group_id,
                    task_name=metadata.task_name,
                    payload_ref=metadata.payload_ref,
                )
                await rollout_channel.put(delivery, async_op=True).async_wait()
            else:
                await rollout_channel.put(result, async_op=True).async_wait()

    async def _release_payload(self, metadata: GroupMetadata) -> None:
        """Drop a discarded group's payload from its channel.

        The actor fetches payloads by key, so a group dropped here would
        never be fetched and its queue would hold the container forever.
        Metadata without a payload ref (the channel path) owns nothing to
        release. A failed remove_key propagates: nothing else would ever
        detect the leak.
        """
        ref = metadata.payload_ref
        if ref is None:
            return
        channel = payload_channel_for(ref.locator, self._payload_channels)
        await channel.remove_key(key=ref.key, async_op=True).async_wait()

    async def release_batch(self, version: int):
        """Request a training batch of the oldest buffered groups.

        If the buffer already holds a full batch it is dispatched from
        here; otherwise the request is held and dispatched by the receive
        coroutine once enough groups have arrived.
        """
        assert self.buffer.pending_release_version is None, (
            "a release request is already pending; the runner must wait "
            "for the actor to consume the previous batch before releasing "
            "the next one."
        )
        assert self._rollout_channel is not None, (
            "release_batch was called before run_continuously wired the "
            "rollout channel."
        )
        self.buffer.pending_release_version = version
        if self.buffer.token_batch_cfg.enabled or self.buffer.can_release():
            await self._dispatch_release(self._rollout_channel)

    async def finish_skipped_batch(self) -> None:
        """Release the admission capacity held by a skipped training batch."""
        self.buffer.finish_skipped_batch()

    async def set_loaded_versions(self, versions: dict[int, int]):
        self.buffer.set_loaded_versions(versions)

    async def get_metrics(self) -> dict:
        return self.buffer.get_step_metrics()

    async def save_checkpoint(
        self, path: str, distillation_manifest: Optional[dict] = None
    ):
        """Write the dataloader state to `path/data.pt` atomically."""
        async with self._dataloader_lock:
            fetched = self.buffer.num_samples_fetched
            if self.buffer.token_batch_cfg.enabled:
                state_dict = {
                    "teacher_states": {
                        key: {
                            "dataloader": self._dataloader_state_dict(state.dataloader),
                            "num_samples_fetched": state.num_samples_fetched,
                            "ema_tokens_per_group": state.ema_tokens_per_group,
                            "credit_tokens": state.credit_tokens,
                        }
                        for key, state in self.buffer.teacher_states.items()
                    }
                }
            else:
                state_dict = self._dataloader_state_dict(self.buffer.dataloader)
        if distillation_manifest is not None:
            state_dict["distillation_manifest"] = distillation_manifest
        if self.buffer.token_batch_cfg.enabled:
            self.log_info(
                f"RolloutBuffer checkpoint: fetched {fetched} samples across Teachers."
            )
        else:
            dropped = sum(
                sum(task["num_dropped_groups"].values())
                for task in self.buffer.tasks.values()
            )
            finished = sum(
                task["num_finished_groups"] for task in self.buffer.tasks.values()
            )
            released = finished - dropped - self.buffer._buffered_groups()
            # A resume skips the prompts fetched beyond the released and dropped groups.
            skipped = fetched - released - dropped
            self.log_info(
                f"RolloutBuffer checkpoint: fetched "
                f"{fetched} samples, {released} "
                f"groups released to training, {dropped} dropped; a resume "
                f"will skip {skipped} prompts that were issued ahead of the "
                f"resume point."
            )
        local_mkdir_safe(path)
        local_path = os.path.join(path, "data.pt")
        tmp_path = f"{local_path}.tmp"
        try:
            torch.save(state_dict, tmp_path)
            os.replace(tmp_path, local_path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    @staticmethod
    def _dataloader_state_dict(dataloader: StatefulDataLoader) -> dict:
        state_dict = dataloader.state_dict()
        if isinstance(dataloader.sampler, _RolloutRandomSampler):
            state_dict["epoch_start_rng_state"] = (
                dataloader.sampler.epoch_start_rng_state
            )
        return state_dict

    def _restore_dataloader(
        self, dataloader: StatefulDataLoader, state_dict: dict
    ) -> None:
        rng_state = state_dict.pop("epoch_start_rng_state", None)
        sampler = dataloader.sampler
        if isinstance(sampler, _RolloutRandomSampler):
            if rng_state is None:
                self.log_warning(
                    "This checkpoint has no shuffle RNG state. Resuming from the "
                    "configured seed may change sample order after the first epoch."
                )
            else:
                sampler.generator.set_state(rng_state)
                sampler.epoch_start_rng_state = rng_state
        dataloader.load_state_dict(state_dict)

    async def load_checkpoint(
        self, path: str, start_step: int, distillation_manifest: dict | None = None
    ):
        """Load the dataloader state; `start_step` is accepted for the
        synchronous runner's checkpoint interface and unused here (admission
        does not depend on the training step).

        Only the dataloader state depends on `data.pt` existing; without
        it the buffer starts from the beginning of the dataset.
        """
        from rlinf.workers.teacher.runtime import validate_checkpoint_manifest

        local_path = os.path.join(path, "data.pt")
        if not os.path.exists(local_path):
            validate_checkpoint_manifest(None, distillation_manifest)
            self.log_warning(
                f"No dataloader state found at {local_path}; the buffer "
                f"starts from the beginning of the dataset."
            )
            return
        state_dict = torch.load(local_path, weights_only=False)
        validate_checkpoint_manifest(
            state_dict.pop("distillation_manifest", None), distillation_manifest
        )
        async with self._dataloader_lock:
            cfg = self.buffer.token_batch_cfg
            saved_teachers = state_dict.get("teacher_states")
            if cfg.enabled:
                teachers = self.buffer.teacher_states
                if saved_teachers is None or saved_teachers.keys() != teachers.keys():
                    found = tuple(saved_teachers or ())
                    raise ValueError(
                        f"Expected token-batch checkpoint state for Teachers {tuple(teachers)}, found {found}."
                    )
                for key, state in teachers.items():
                    saved = saved_teachers[key]
                    self._restore_dataloader(state.dataloader, saved["dataloader"])
                    state.ema_tokens_per_group = saved["ema_tokens_per_group"]
                    state.credit_tokens = (
                        saved["credit_tokens"]
                        if cfg.min_teacher_ratio_scale < 1.0 and cfg.rebalance_credit
                        else 0
                    )
                    state.num_samples_fetched = saved["num_samples_fetched"]
                self.buffer.num_samples_fetched = sum(
                    state.num_samples_fetched for state in teachers.values()
                )
                self._teacher_data_iters.clear()
                self.buffer._admission_event.set()
            else:
                if saved_teachers is not None:
                    raise ValueError(
                        "Expected a group-batch checkpoint, found token-batch state."
                    )
                self._restore_dataloader(self.buffer.dataloader, state_dict)
                self._data_iter = None

    async def stop(self):
        """Cancel the resident coroutines; in-flight prompts are dropped."""
        if self._resident_task is not None and not self._resident_task.done():
            self._resident_task.cancel()
