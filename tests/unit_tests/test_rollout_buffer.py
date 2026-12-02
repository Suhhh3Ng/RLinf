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

"""Unit tests for the rollout buffer worker of the async agent runner.

Covers the buffer's admission budget and release order, the discard
paths (equal-reward, staleness, task-declared, drop limit), the
checkpoint round-trip of its dataloader, and the worker's resident
coroutines over fake channels. No Ray or sglang is launched.
"""

import asyncio
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset

from rlinf.data.datasets.common.item import DatasetItem
from rlinf.data.schema import DiscardedGroup, GroupMetadata, PayloadRef
from rlinf.data.schema.distillation import TeacherTargets
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupCompleted,
    RolloutBatchShard,
    StreamedTurnResult,
)
from rlinf.scheduler import Worker
from rlinf.workers.rollout_buffer.rollout_buffer_worker import (
    RolloutBuffer,
    RolloutBufferWorker,
)


def _cfg(
    rollout_batch_size: int = 4,
    max_inflight_groups: int = 8,
    max_buffered_groups: int = 8,
    num_samples: int = 64,
    shuffle: bool = False,
    reject_equal_reward: bool = False,
    max_actor_accept_staleness: int | None = None,
    max_dropped_groups_per_step: int = 1000,
    task_name: str | None = None,
):
    algorithm = {
        "group_size": 2,
        "max_num_gen_batches": 1,
        "sampling_params": {"temperature": 1.0},
    }
    if reject_equal_reward:
        algorithm["down_sampling"] = {
            "do_down_sampling": True,
            "down_sampling_config": {"reject_equal_reward": True},
        }
    agentloop = {}
    if max_actor_accept_staleness is not None:
        agentloop["max_actor_accept_staleness"] = max_actor_accept_staleness
    if task_name is not None:
        agentloop["task_name"] = task_name
    return OmegaConf.create(
        {
            "data": {
                "rollout_batch_size": rollout_batch_size,
                "shuffle": shuffle,
                "num_workers": 0,
                "seed": 1,
                "max_prompt_length": 8,
            },
            "runner": {"seq_length": 16},
            "algorithm": algorithm,
            "agentloop": agentloop,
            "rollout_buffer": {
                "max_inflight_groups": max_inflight_groups,
                "max_buffered_groups": max_buffered_groups,
                "max_dropped_groups_per_step": max_dropped_groups_per_step,
            },
        }
    )


class _ToyDataset(Dataset):
    """Minimal dataset yielding collate-compatible DatasetItems."""

    def __init__(self, num_samples: int = 64):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return DatasetItem(
            prompt=torch.tensor([idx, idx + 1, idx + 2], dtype=torch.long),
            length=3,
            answer=f"a{idx}",
            idx=idx,
        )


class _QueueChannel:
    """Channel double whose get() waits when empty, like a real Channel."""

    def __init__(self):
        self._queue: asyncio.Queue = asyncio.Queue()

    def put(self, item, key=None, async_op=False):
        self._queue.put_nowait(item)

        async def _wait():
            return None

        return mock.MagicMock(async_wait=_wait)

    def get(self, key=None, async_op=False):
        async def _wait():
            return await self._queue.get()

        return mock.MagicMock(async_wait=_wait)

    def get_nowait(self, key=None):
        return self._queue.get_nowait()


class _RecordingPayloadChannel:
    """A payload channel that records the keys it is asked to drop."""

    def __init__(self, name="Payload"):
        self.name = name
        self.removed: list = []

    def remove_key(self, key, async_op=False):
        self.removed.append(key)

        async def _wait():
            return None

        return mock.MagicMock(async_wait=_wait)


def _ref_result(group_id, earliest_version, key=None):
    """A finished group delivered by reference, as the session server sends it:
    the metadata itself, with the group's payload left in its channel."""
    return GroupMetadata(
        group_id=group_id,
        task_name=None,
        rewards=[1.0, 0.5],
        earliest_version=earliest_version,
        completion_version=earliest_version,
        num_gen_tokens=0,
        num_generate_calls=0,
        payload_ref=PayloadRef(
            locator="channel://Payload", key=group_id if key is None else key
        ),
    )


def _result(group_id=None, earliest_version=None, rewards=None, task_name=None):
    """A single-group DynamicRolloutResult double.

    `group_metadata()` mirrors the real method's contract; other fields
    are absent because no buffer path reads them.
    """

    def group_metadata():
        return GroupMetadata(
            group_id=group_id,
            task_name=task_name,
            rewards=rewards,
            earliest_version=earliest_version,
            completion_version=earliest_version,
            num_gen_tokens=1,
            num_generate_calls=1,
        )

    return SimpleNamespace(group_id=group_id, group_metadata=group_metadata)


class _BufferFixture:
    """A RolloutBuffer without the dataloader (tests patch it out)."""

    @staticmethod
    def make(
        rollout_batch_size=4,
        max_inflight_groups=8,
        max_buffered_groups=8,
        loaded_versions=None,
    ):
        with mock.patch.object(RolloutBuffer, "_build_dataloader"):
            buffer = RolloutBuffer(
                _cfg(
                    rollout_batch_size,
                    max_inflight_groups=max_inflight_groups,
                    max_buffered_groups=max_buffered_groups,
                ),
                None,
            )
        buffer.dataloader = None
        if loaded_versions is not None:
            buffer.loaded_versions = dict(loaded_versions)
        return buffer


def _make_worker(
    rollout_batch_size=2,
    max_inflight_groups=8,
    max_buffered_groups=8,
    num_samples=8,
    reject_equal_reward=False,
    max_actor_accept_staleness=None,
    max_dropped_groups_per_step=1000,
    task_name=None,
):
    """A RolloutBufferWorker with the loop state but no Worker init."""
    cfg = _cfg(
        rollout_batch_size,
        max_inflight_groups=max_inflight_groups,
        max_buffered_groups=max_buffered_groups,
        reject_equal_reward=reject_equal_reward,
        max_actor_accept_staleness=max_actor_accept_staleness,
        max_dropped_groups_per_step=max_dropped_groups_per_step,
        task_name=task_name,
    )
    worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
    worker.cfg = cfg
    worker.buffer = RolloutBuffer(cfg, _ToyDataset(num_samples))
    # This double holds the parsed flag directly; parsing from cfg is
    # covered by test_reject_equal_flag_is_parsed_from_repo_shape.
    worker.reject_equal_reward = reject_equal_reward
    worker.max_actor_accept_staleness = max_actor_accept_staleness
    worker.max_dropped_groups_per_step = max_dropped_groups_per_step
    worker.task_name = task_name
    worker.log_warning = mock.MagicMock()
    worker.log_info = mock.MagicMock()
    worker._resident_task = None
    worker._data_iter = None
    worker._rollout_channel = None
    worker._dataloader_lock = asyncio.Lock()
    return worker


def _task_state(buffer: RolloutBuffer, task_name=None) -> dict:
    """The buffer's per-task state for `task_name` (None = no task)."""
    return buffer._task(task_name)


def test_async_epoch_counts_prompt_groups():
    from rlinf.runners.async_agent_runner import AsyncAgentRunner

    cfg = _cfg(rollout_batch_size=2)
    cfg.runner.max_epochs = 1
    cfg.runner.max_steps = -1
    cfg.algorithm.max_num_gen_batches = 3
    cfg.data.val_rollout_batch_size = None
    dataset = _ToyDataset(8)
    runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
    runner.cfg = cfg
    runner._build_dataloader(dataset, None)
    runner._set_max_steps()
    buffer = RolloutBuffer(cfg, dataset)
    assert runner.max_steps == 4
    assert [
        idx for batch in buffer.dataloader for idx in batch["idx"].tolist()
    ] == list(range(8))


def test_async_token_batch_steps_and_checkpoint_use_buffer(tmp_path):
    from rlinf.runners.async_agent_runner import AsyncAgentRunner

    cfg = _token_cfg()
    cfg.runner.max_epochs = 1
    checkpoint = tmp_path / "global_step_4"
    (checkpoint / "data").mkdir(parents=True)
    torch.save({"teacher_states": {}}, checkpoint / "data/data.pt")
    cfg.runner.resume_dir = str(checkpoint)
    dataset = _TeacherDataset()
    runner = object.__new__(AsyncAgentRunner)
    runner.cfg = cfg

    runner._build_dataloader(dataset, None)
    runner._set_max_steps()

    assert runner.train_dataset is dataset
    assert runner.val_dataset is None
    assert runner.train_dataloader is None and runner.val_dataloader is None
    assert runner.max_steps == cfg.runner.max_steps == 5

    runner.actor = mock.Mock()
    runner.agent_loop = mock.Mock()
    runner.rollout_buffer = mock.Mock()
    runner.teacher_runtime = mock.Mock()
    runner.reward = runner.critic = None
    runner.has_dedicated_actor_inference = False
    runner.init_actor_critic_workers()

    assert runner.global_steps == 4
    runner.rollout_buffer.load_checkpoint.assert_called_once_with(
        str(checkpoint / "data"),
        start_step=4,
        distillation_manifest=runner.teacher_runtime.manifest,
    )
    runner.actor.load_checkpoint.assert_called_once_with(str(checkpoint / "actor"))


class TestAdmissionByCapacity:
    """The two admission conditions of the rollout buffer."""

    def test_both_conditions_free_admits(self):
        """With capacity in flight and in the buffer, admission passes."""
        buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=2)
        assert buffer._admission_block_reason() is None

    def test_inflight_limit_alone_blocks(self):
        """In-flight groups at the limit block admission by themselves."""
        buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
        buffer.issue_group(0, None)
        buffer.issue_group(0, None)
        assert buffer._admission_block_reason() == "inflight_limit"

    def test_buffer_full_alone_blocks(self):
        """Buffered groups at the limit block admission by themselves."""
        buffer = _BufferFixture.make(max_inflight_groups=8, max_buffered_groups=2)
        for group_id in range(2):
            buffer.issue_group(group_id, None)
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        assert buffer._admission_block_reason() == "buffer_full"

    def test_inflight_groups_count_toward_the_buffer_cap(self):
        """Groups still in flight block admission once the total reaches
        the buffer cap, even with the buffer itself below it."""
        buffer = _BufferFixture.make(max_inflight_groups=8, max_buffered_groups=4)
        for group_id in range(2):
            buffer.issue_group(group_id, None)
        buffer.record_result(_result(0), _result(0).group_metadata())
        # 1 in flight + 1 buffered: two more fit, the third is blocked.
        assert buffer._admission_block_reason() is None
        for group_id in (2, 3):
            buffer.issue_group(group_id, None)
        assert buffer._buffered_groups() == 1
        assert buffer._admission_block_reason() == "buffer_full"

    def test_one_result_at_the_limit_frees_one_slot(self):
        """A single result at the in-flight limit admits exactly one group."""

        async def run():
            buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
            for _ in range(2):
                buffer.issue_group(0, None)
            slot_taken = False

            async def issue_if_admitted():
                nonlocal slot_taken
                await buffer.wait_for_admission_slot()
                slot_taken = True

            waiter = asyncio.create_task(issue_if_admitted())
            await asyncio.sleep(0.05)
            assert not slot_taken
            # One group returns: one replacement may be issued, not two.
            buffer.record_result(_result(0), _result(0).group_metadata())
            await asyncio.wait_for(waiter, timeout=5)
            buffer.issue_group(0, None)
            assert buffer._admission_block_reason() == "inflight_limit"

        asyncio.run(run())

    def test_one_discard_at_the_limit_frees_one_slot(self):
        """A discard record at the in-flight limit admits exactly one group."""

        async def run():
            buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
            for _ in range(2):
                buffer.issue_group(0, None)
            slot_taken = False

            async def issue_if_admitted():
                nonlocal slot_taken
                await buffer.wait_for_admission_slot()
                slot_taken = True

            waiter = asyncio.create_task(issue_if_admitted())
            await asyncio.sleep(0.05)
            assert not slot_taken
            buffer.drop_group(0, "task_rule", 1000, already_buffered=False)
            await asyncio.wait_for(waiter, timeout=5)
            buffer.issue_group(0, None)
            assert buffer._admission_block_reason() == "inflight_limit"

        asyncio.run(run())

    def test_buffer_full_recovers_after_actor_handoff(self):
        """A full buffer admits again once a batch is handed to the actor."""

        async def run():
            buffer = _BufferFixture.make(
                rollout_batch_size=2, max_inflight_groups=8, max_buffered_groups=2
            )
            for group_id in range(2):
                buffer.issue_group(group_id, None)
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )
            slot_taken = False

            async def issue_if_admitted():
                nonlocal slot_taken
                await buffer.wait_for_admission_slot()
                slot_taken = True

            waiter = asyncio.create_task(issue_if_admitted())
            await asyncio.sleep(0.05)
            assert not slot_taken
            # The release empties the buffer: admission recovers.
            buffer.release_groups()
            await asyncio.wait_for(waiter, timeout=5)
            assert slot_taken

        asyncio.run(run())

    def test_wake_without_capacity_keeps_waiting(self):
        """A wake-up that frees no capacity does not hand a slot out."""

        async def run():
            buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
            for _ in range(2):
                buffer.issue_group(0, None)
            slot_taken = False

            async def issue_if_admitted():
                nonlocal slot_taken
                await buffer.wait_for_admission_slot()
                slot_taken = True

            waiter = asyncio.create_task(issue_if_admitted())
            await asyncio.sleep(0.05)
            # Loaded versions do not affect admission; the wake frees
            # no in-flight capacity.
            buffer.set_loaded_versions({0: 5, 1: 5})
            await asyncio.sleep(0.05)
            assert not slot_taken
            assert not waiter.done()
            buffer.record_result(_result(0), _result(0).group_metadata())
            await asyncio.wait_for(waiter, timeout=5)
            assert slot_taken

        asyncio.run(run())

    def test_set_loaded_versions_no_longer_wakes_admission(self):
        """A version update does not set the admission event at all."""
        buffer = _BufferFixture.make(max_inflight_groups=2, max_buffered_groups=8)
        for _ in range(2):
            buffer.issue_group(0, None)
        buffer._admission_event.clear()
        buffer.set_loaded_versions({0: 5, 1: 5})
        assert not buffer._admission_event.is_set()


class TestPerTaskState:
    """The buffer's per-task keyed state."""

    def test_state_is_keyed_by_task_name(self):
        """Issue, buffer and drop file their state under the task key."""
        buffer = _BufferFixture.make()
        buffer.issue_group(0, "searchr1")
        buffer.record_result(
            _result(group_id=0, task_name="searchr1"),
            _result(group_id=0, task_name="searchr1").group_metadata(),
        )
        task = _task_state(buffer, "searchr1")
        assert task["num_issued_groups"] == 1
        assert task["num_finished_groups"] == 1
        assert set(task["buffer"]) == {0}
        assert buffer.tasks.keys() == {"searchr1"}

    def test_inflight_and_buffer_count_across_tasks(self):
        """Gauges sum over the per-task state."""
        buffer = _BufferFixture.make()
        for group_id, task_name in [(0, "searchr1"), (1, "code")]:
            buffer.issue_group(group_id, task_name)
        buffer.record_result(
            _result(group_id=0, task_name="searchr1"),
            _result(group_id=0, task_name="searchr1").group_metadata(),
        )
        assert buffer.inflight_groups() == 1
        assert buffer._buffered_groups() == 1

    def test_release_takes_the_oldest_groups_across_tasks(self):
        """A release still returns the oldest buffered groups to the actor."""
        buffer = _BufferFixture.make(rollout_batch_size=2)
        group_ids = {}
        for sample, task_name in [(0, "searchr1"), (1, "code"), (2, "searchr1")]:
            group_ids[sample] = buffer.issue_group(sample, task_name)[0]
            buffer.record_result(
                _result(group_id=group_ids[sample], task_name=task_name),
                _result(
                    group_id=group_ids[sample], task_name=task_name
                ).group_metadata(),
            )
        released = buffer.release_groups()
        assert [result.group_id for _, result in released] == [
            group_ids[0],
            group_ids[1],
        ]
        assert set(_task_state(buffer, "searchr1")["buffer"]) == {group_ids[2]}
        assert _task_state(buffer, "code")["buffer"] == {}

    def test_result_routes_by_the_issue_record_not_the_producer(self):
        """A result whose task stamp differs from issue time files under
        the issuing task, and the issue record is consumed."""
        buffer = _BufferFixture.make()
        buffer.issue_group(0, "searchr1")
        buffer.record_result(
            _result(group_id=0, task_name=None),
            _result(group_id=0, task_name=None).group_metadata(),
        )
        assert _task_state(buffer, "searchr1")["num_finished_groups"] == 1
        assert buffer.tasks.keys() == {"searchr1"}
        assert buffer.group_tasks == {}

    def test_discard_routes_by_the_issue_record_not_the_producer(self):
        """A receive-time drop files under the task the group was issued
        under, regardless of any name the record carries."""
        buffer = _BufferFixture.make()
        buffer.issue_group(0, "searchr1")
        buffer.drop_group(0, "task_rule", 1000, already_buffered=False)
        task = _task_state(buffer, "searchr1")
        assert task["num_dropped_groups"] == {"task_rule": 1}
        assert task["num_finished_groups"] == 1
        assert buffer.group_tasks == {}

    def test_result_for_an_unknown_group_raises(self):
        """A result for a group never issued here is a producer bug."""
        buffer = _BufferFixture.make()
        with pytest.raises(ValueError, match="unknown group id 7"):
            buffer.record_result(_result(7), _result(7).group_metadata())

    def test_discard_for_an_unknown_group_raises(self):
        """A receive-time drop for a group never issued here fails."""
        buffer = _BufferFixture.make()
        with pytest.raises(ValueError, match="unknown group id 7"):
            buffer.drop_group(7, "task_rule", 1000, already_buffered=False)


class TestRelease:
    def test_async_opd_fifo_and_capacity_until_publication(self):
        cfg = _cfg(rollout_batch_size=2, max_inflight_groups=3, max_buffered_groups=3)
        cfg.runner.execution_mode = "separate_async"
        cfg.distillation = {
            "enabled": True,
            "teacher_models": {"x": {"model_path": "x"}},
        }
        buffer = RolloutBuffer(cfg, _ToyDataset(8))
        buffer.set_loaded_versions({0: 4})
        groups = [buffer.issue_group(i, "math")[0] for i in range(3)]
        for i in reversed(groups):
            result = _result(group_id=i, earliest_version=3, task_name="math")
            buffer.record_result(result, result.group_metadata())
        assert [res.group_id for _, res in buffer.release_groups()] == [2, 1]
        assert buffer._admission_block_reason() == "buffer_full"
        buffer.set_loaded_versions({0: 4})
        assert buffer._admission_block_reason() == "buffer_full"
        buffer.set_loaded_versions({0: 5})
        assert buffer._admission_block_reason() is None

    """Release of buffered groups."""

    def test_async_opd_releases_next_batch_after_skip(self):
        async def run():
            cfg = _cfg(
                rollout_batch_size=1, max_inflight_groups=2, max_buffered_groups=2
            )
            cfg.runner.execution_mode = "separate_async"
            cfg.distillation = {
                "enabled": True,
                "teacher_models": {"x": {"model_path": "x"}},
            }
            buffer = RolloutBuffer(cfg, _ToyDataset())
            buffer.set_loaded_versions({0: 4})
            groups = []
            for sample_idx in range(2):
                group_id, version = buffer.issue_group(sample_idx, "math")
                metadata = _ref_result(group_id, version)
                buffer.record_result(None, metadata)
                groups.append(metadata)

            assert buffer.release_groups() == [(groups[0], None)]
            admission = asyncio.create_task(buffer.wait_for_admission_slot())
            await asyncio.sleep(0)
            assert not admission.done()

            buffer.finish_skipped_batch()
            await asyncio.wait_for(admission, timeout=1)
            assert buffer.min_loaded_version() == 4
            assert buffer.can_release()
            assert buffer.release_groups() == [(groups[1], None)]

        asyncio.run(run())

    def test_release_takes_the_oldest_groups_in_order(self):
        """Released results come out in group-id order."""
        buffer = _BufferFixture.make(rollout_batch_size=3)
        # Issue in shuffled order: group ids are assigned in issue order.
        group_ids = [buffer.issue_group(sample, None)[0] for sample in [5, 1, 9]]
        for group_id in group_ids:
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        released = buffer.release_groups()
        assert [result.group_id for _, result in released] == sorted(group_ids)

    def test_release_removes_the_groups_from_the_buffer(self):
        """Released groups leave the buffer and the issue-version dict."""
        buffer = _BufferFixture.make(rollout_batch_size=2, loaded_versions={0: 1})
        group_ids = [buffer.issue_group(sample, None)[0] for sample in range(3)]
        for group_id in group_ids:
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        buffer.release_groups()
        task = _task_state(buffer, None)
        assert set(task["buffer"]) == {group_ids[2]}
        assert set(task["issue_versions"]) == {group_ids[2]}

    def test_can_release_requires_a_full_batch(self):
        """can_release flips only at rollout_batch_size groups."""
        buffer = _BufferFixture.make(rollout_batch_size=3)
        group_ids = [buffer.issue_group(sample, None)[0] for sample in range(3)]
        assert not buffer.can_release()
        buffer.record_result(
            _result(group_ids[0]), _result(group_ids[0]).group_metadata()
        )
        buffer.record_result(
            _result(group_ids[1]), _result(group_ids[1]).group_metadata()
        )
        assert not buffer.can_release()
        buffer.record_result(
            _result(group_ids[2]), _result(group_ids[2]).group_metadata()
        )
        assert buffer.can_release()


class TestRecordResult:
    """Buffering of finished groups."""

    def test_results_without_group_id_raise(self):
        """Merged or split results (group_id None) fail the buffer."""
        buffer = _BufferFixture.make()
        with pytest.raises(ValueError, match="without a group id"):
            buffer.record_result(_result(None), _result(None).group_metadata())
        assert _task_state(buffer, None)["buffer"] == {}
        group_id = buffer.issue_group(0, None)[0]
        assert (
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
            == group_id
        )
        assert _task_state(buffer, None)["buffer"][group_id][1].group_id == group_id

    def test_inflight_counts_issued_minus_finished(self):
        """In-flight groups drop back to zero as results arrive."""
        buffer = _BufferFixture.make(rollout_batch_size=4)
        issued = [buffer.issue_group(0, None)[0] for _ in range(4)]
        assert buffer.inflight_groups() == 4
        for group_id in issued[:2]:
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        assert buffer.inflight_groups() == 2
        for group_id in issued[2:]:
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        assert buffer.inflight_groups() == 0


class TestStepMetrics:
    """Step-scoped metrics of the buffer."""

    def test_metrics_drain_and_reset(self):
        """Per-step counters reset; gauges read live values."""
        buffer = _BufferFixture.make(rollout_batch_size=4)
        for _ in range(2):
            buffer.issue_group(0, None)
        buffer.record_result(_result(0), _result(0).group_metadata())
        metrics = buffer.get_step_metrics()
        assert metrics["issued_groups"] == 2
        assert metrics["inflight_groups"] == 1
        assert metrics["size"] == 1
        metrics = buffer.get_step_metrics()
        assert metrics["issued_groups"] == 0
        assert metrics["inflight_groups"] == 1

    def test_inflight_group_limit_equals_the_configured_value(self):
        """The limit metric mirrors the configured max_inflight_groups."""
        buffer = _BufferFixture.make(max_inflight_groups=5)
        metrics = buffer.get_step_metrics()
        assert metrics["inflight_group_limit"] == 5

    def test_admission_wait_split_by_reason(self):
        """Blocked time is reported per reason, as a window fraction."""

        async def run():
            # In-flight limit of 1 with a roomier buffer, so each phase is
            # blocked by exactly one condition.
            buffer = _BufferFixture.make(
                rollout_batch_size=1, max_inflight_groups=1, max_buffered_groups=8
            )
            buffer.issue_group(0, None)
            first = buffer.get_step_metrics()
            assert first["admission_wait_buffer_full"] == 0.0
            assert first["admission_wait_inflight_limit"] == 0.0

            async def wait_once():
                await buffer.wait_for_admission_slot()

            # Blocked by the in-flight limit, then unblocked by a result.
            waiter = asyncio.create_task(wait_once())
            await asyncio.sleep(0.05)
            assert not waiter.done()
            buffer.record_result(_result(0), _result(0).group_metadata())
            await asyncio.wait_for(waiter, timeout=5)
            assert buffer._step_admission_wait["buffer_full"] == 0.0

            # Fill the buffer to its limit, then blocked by the buffer and
            # unblocked by a release.
            for sample in range(1, 8):
                buffer.issue_group(sample, None)
                buffer.record_result(_result(sample), _result(sample).group_metadata())
            assert buffer._admission_block_reason() == "buffer_full"
            waiter = asyncio.create_task(wait_once())
            await asyncio.sleep(0.05)
            assert not waiter.done()
            buffer.release_groups()
            await asyncio.wait_for(waiter, timeout=5)
            metrics = buffer.get_step_metrics()
            assert 0.0 < metrics["admission_wait_inflight_limit"] <= 1.0
            assert 0.0 < metrics["admission_wait_buffer_full"] <= 1.0

        asyncio.run(run())

    def test_admission_wait_spans_metrics_windows(self):
        """A wait crossing two metrics reads lands in each window."""

        async def run():
            buffer = _BufferFixture.make(max_inflight_groups=1)
            buffer.issue_group(0, None)
            buffer.get_step_metrics()  # open the first window

            async def wait_once():
                await buffer.wait_for_admission_slot()

            waiter = asyncio.create_task(wait_once())
            await asyncio.sleep(0.05)
            assert not waiter.done()
            # First read mid-wait: the elapsed part of the wait is already
            # charged, and the next window starts from this read.
            first = buffer.get_step_metrics()
            assert 0.0 < first["admission_wait_inflight_limit"] <= 1.0
            assert not waiter.done()
            await asyncio.sleep(0.05)
            # Second read mid-wait: only the part since the first read.
            second = buffer.get_step_metrics()
            assert 0.0 < second["admission_wait_inflight_limit"] <= 1.0
            # The wait then ends; whatever accrued after the second read
            # belongs to the next window and stays within it.
            buffer.record_result(_result(0), _result(0).group_metadata())
            await asyncio.wait_for(waiter, timeout=5)
            third = buffer.get_step_metrics()
            assert 0.0 <= third["admission_wait_inflight_limit"] <= 1.0

        asyncio.run(run())

    def test_batch_issue_version_metrics(self):
        """A released batch reports its distinct and oldest-issue share."""
        buffer = _BufferFixture.make(rollout_batch_size=3)
        for sample, version in enumerate([0, 0, 1]):
            group_id = buffer.issue_group(sample, None)[0]
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
            buffer._task(None)["issue_versions"][group_id] = version
        buffer.release_groups()
        metrics = buffer.get_step_metrics()
        assert metrics["batch_issue_versions"] == 2
        assert metrics["batch_oldest_issue_version_ratio"] == 2 / 3


class TestCheckpoint:
    """Dataloader checkpoint round-trip of the buffer."""

    @staticmethod
    def _make_worker(cfg, dataset=None):
        worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
        worker._data_iter = None
        worker.buffer = RolloutBuffer(
            cfg, _ToyDataset(8) if dataset is None else dataset
        )
        worker.log_warning = mock.MagicMock()
        worker.log_info = mock.MagicMock()
        worker._dataloader_lock = asyncio.Lock()
        return worker

    def test_save_then_load_resumes_the_iteration_position(self):
        """After a reload, the dataloader continues after the saved batch."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = self._make_worker(_cfg(rollout_batch_size=4))

            data_iter = iter(worker.buffer.dataloader)
            first = next(data_iter)["idx"].tolist()
            asyncio.run(worker.save_checkpoint(tmp_dir))

            reloaded = self._make_worker(_cfg(rollout_batch_size=4))
            asyncio.run(reloaded.load_checkpoint(tmp_dir, start_step=1))
            second = next(iter(reloaded.buffer.dataloader))["idx"].tolist()
            assert second[0] == first[0] + 4

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_mid_epoch_shuffle_resume(self, tmp_path, num_workers):
        cfg = _cfg(rollout_batch_size=2, shuffle=True)
        cfg.data.num_workers = num_workers

        async def run():
            original = self._make_worker(cfg)
            await original.save_checkpoint(tmp_path)
            batches = len(original.buffer.dataloader)
            for _ in range(batches + 1):
                await original._next_batch()
            await original.save_checkpoint(tmp_path)
            restored = self._make_worker(cfg)
            await restored.load_checkpoint(tmp_path, start_step=batches + 1)
            for _ in range(batches * 2 - 1):
                expected = await original._next_batch()
                actual = await restored._next_batch()
                assert actual["idx"].tolist() == expected["idx"].tolist()

        asyncio.run(run())

    def test_resume_checks_legacy_teacher_identity_and_route(self, tmp_path):
        from rlinf.workers.teacher.backend import TeacherModelInfo

        info = TeacherModelInfo("model", "original-tokenizer", 8, 32, "mapping", 5)
        legacy = {
            "loss": {"topk": 2},
            "route_field": "data_source",
            "models": {"default": {"identity": info.checkpoint_identity()}},
        }
        current = {**legacy, "loss": {"topk": 2, "mc_k": 1}}
        cfg = _cfg(rollout_batch_size=4)
        worker = self._make_worker(cfg)
        asyncio.run(worker.save_checkpoint(tmp_path, legacy))
        restored = self._make_worker(cfg)
        asyncio.run(restored.load_checkpoint(tmp_path, 0, current))
        for mismatch in (
            {**current, "route_field": "task"},
            {
                **current,
                "models": {"default": {"identity": {"model_fingerprint": "changed"}}},
            },
        ):
            with pytest.raises(ValueError, match="Teacher identities"):
                asyncio.run(restored.load_checkpoint(tmp_path, 0, mismatch))

    def test_save_during_epoch_rollover(self, tmp_path):
        cfg = _cfg(rollout_batch_size=2, shuffle=True)

        async def run():
            loop = asyncio.get_running_loop()
            reading = asyncio.Event()
            resume_read = threading.Event()

            class PausedDataset(_ToyDataset):
                def __getitem__(self, idx):
                    if pause:
                        loop.call_soon_threadsafe(reading.set)
                        assert resume_read.wait(timeout=10)
                    return super().__getitem__(idx)

            pause = False
            worker = self._make_worker(cfg, PausedDataset(8))
            for _ in range(len(worker.buffer.dataloader)):
                await worker._next_batch()

            pause = True
            fetch = asyncio.create_task(worker._next_batch())
            saving = asyncio.create_task(worker.save_checkpoint(tmp_path))
            try:
                await asyncio.wait_for(reading.wait(), timeout=10)
                assert not saving.done()
            finally:
                resume_read.set()
                await asyncio.gather(fetch, saving)

            assert "fetched 10 samples" in worker.log_info.call_args.args[0]
            restored = self._make_worker(cfg)
            await restored.load_checkpoint(tmp_path, start_step=4)
            for _ in range(len(worker.buffer.dataloader)):
                expected = await worker._next_batch()
                actual = await restored._next_batch()
                assert actual["idx"].tolist() == expected["idx"].tolist()

        asyncio.run(run())

    def test_data_pt_is_written_atomically(self):
        """save_checkpoint leaves no .tmp file behind."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = self._make_worker(_cfg(rollout_batch_size=4))
            asyncio.run(worker.save_checkpoint(tmp_dir))
            assert os.path.isfile(os.path.join(tmp_dir, "data.pt"))
            assert not os.path.exists(os.path.join(tmp_dir, "data.pt.tmp"))

    def test_missing_state_warns(self):
        """Without data.pt the dataset restarts, with a warning."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = self._make_worker(_cfg(rollout_batch_size=4))
            asyncio.run(worker.load_checkpoint(tmp_dir, start_step=5))
            worker.log_warning.assert_called_once()

    def test_save_checkpoint_logs_the_resume_skip_count(self):
        """The info log counts prompts a resume will skip."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            worker = self._make_worker(_cfg(rollout_batch_size=4))
            buffer = worker.buffer
            # Two fetched batches of 4: 8 samples taken from the
            # dataloader. 4 groups were released to training, 2 dropped,
            # 2 still buffered: a resume skips the remaining 2.
            buffer.num_samples_fetched = 8
            for group_id in range(8):
                buffer.issue_group(group_id, None)
            for group_id in range(4):
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )
            buffer.release_groups()
            for group_id in (4, 5):
                buffer.drop_group(
                    group_id, "equal_reward", 1000, already_buffered=False
                )
            for group_id in (6, 7):
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )

            asyncio.run(worker.save_checkpoint(tmp_dir))

            worker.log_info.assert_called_once()
            message = worker.log_info.call_args[0][0]
            assert "fetched 8 samples" in message
            assert "4 groups released" in message
            assert "2 dropped" in message
            assert "skip 2 prompts" in message

    def test_skip_count_after_a_resume_counts_only_this_process(self):
        """After a resume the skip count restarts from the reload.

        A fresh process loads data.pt, fetches on, and saves again: the
        log must count only what the new process fetched, dropped, and
        buffered — not the samples the previous process consumed.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            first = self._make_worker(_cfg(rollout_batch_size=4))
            buffer = first.buffer
            buffer.num_samples_fetched = 8
            for group_id in range(8):
                buffer.issue_group(group_id, None)
            for group_id in range(4):
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )
            buffer.release_groups()
            for group_id in (4, 5):
                buffer.drop_group(
                    group_id, "equal_reward", 1000, already_buffered=False
                )
            for group_id in (6, 7):
                buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )
            asyncio.run(first.save_checkpoint(tmp_dir))
            first.log_info.reset_mock()

            # The reloaded worker: the dataloader fast-forwards past the
            # first 8 samples, then this process fetches one more batch
            # of 4. 2 groups are dropped, 2 are buffered.
            second = self._make_worker(_cfg(rollout_batch_size=4))
            asyncio.run(second.load_checkpoint(tmp_dir, start_step=1))
            data_iter = iter(second.buffer.dataloader)
            next(data_iter)
            second.buffer.num_samples_fetched = 4
            for group_id in range(4):
                second.buffer.issue_group(group_id, None)
            for group_id in (0, 1):
                second.buffer.drop_group(
                    group_id, "stale", 1000, already_buffered=False
                )
            for group_id in (2, 3):
                second.buffer.record_result(
                    _result(group_id), _result(group_id).group_metadata()
                )

            asyncio.run(second.save_checkpoint(tmp_dir))

            message = second.log_info.call_args[0][0]
            assert "fetched 4 samples" in message
            assert "0 groups released" in message
            assert "2 dropped" in message
            assert "skip 2 prompts" in message


class TestWorkerResident:
    """The worker's resident coroutines over fake channels."""

    @staticmethod
    def _make_worker(**kwargs):
        return _make_worker(**kwargs)

    def test_issue_buffer_release_round_trip(self):
        """Prompts are issued, results buffered, a release reaches the actor."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                # The initial capacity issues both prompts.
                request = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                second = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                assert request.group_ids == [0]
                assert second.group_ids == [1]
                assert request.n == 2 and len(request.input_ids) == 1

                # Results come back; the batch is not released until asked.
                agent_output_channel.put(_result(group_id=0))
                agent_output_channel.put(_result(group_id=1))
                await asyncio.sleep(0.05)
                assert rollout_channel._queue.empty()

                await worker.release_batch(version=0)
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [0, 1]
                assert worker.buffer.pending_release_version is None
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_a_stale_group_releases_its_payload_at_arrival(self):
        """A group too stale when it arrives is dropped, and the payload its
        reference names is removed from the channel: nothing would fetch it."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, max_actor_accept_staleness=1)
            worker.buffer.loaded_versions = {0: 5}
            payload_channel = _RecordingPayloadChannel()
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel,
                    dataloader_channel,
                    rollout_channel,
                    [payload_channel],
                )
            )
            try:
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_ref_result(0, earliest_version=0))
                for _ in range(100):
                    if payload_channel.removed:
                        break
                    await asyncio.sleep(0.01)
                assert payload_channel.removed == [0]
                assert worker.buffer._task(None)["num_dropped_groups"]["stale"] == 1
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_a_group_stale_only_at_release_releases_its_payload(self):
        """A group that arrives in time but is too stale for the training
        version is dropped at release, and its payload removed."""

        async def run():
            worker = _make_worker(rollout_batch_size=1, max_actor_accept_staleness=1)
            worker.buffer.loaded_versions = {0: 5}
            payload_channel = _RecordingPayloadChannel()
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel,
                    dataloader_channel,
                    rollout_channel,
                    [payload_channel],
                )
            )
            try:
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                # In time for the loaded version (5 - 4 = 1 is not above the
                # limit), and the batch runs under a newer one.
                agent_output_channel.put(_ref_result(0, earliest_version=4))
                await asyncio.sleep(0.05)
                assert payload_channel.removed == []
                await worker.release_batch(version=9)
                for _ in range(100):
                    if payload_channel.removed:
                        break
                    await asyncio.sleep(0.01)
                assert payload_channel.removed == [0]
                assert rollout_channel._queue.empty()
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_release_waits_until_the_batch_is_complete(self):
        """An early release request is held until enough results arrive."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                await worker.release_batch(version=0)
                agent_output_channel.put(_result(group_id=0))
                await asyncio.sleep(0.05)
                # Only one group back: the release is still held.
                assert rollout_channel._queue.empty()
                agent_output_channel.put(_result(group_id=1))
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [0, 1]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_second_release_while_pending_is_rejected(self):
        """A release request while one is pending fails the assert."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                # Wait for the first prompt: the resident coroutines are up
                # and the release channel is wired by then.
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                await worker.release_batch(version=0)
                try:
                    await worker.release_batch(version=1)
                    raise AssertionError("expected the second release to fail")
                except AssertionError as e:
                    assert "already pending" in str(e)
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_results_without_group_id_fail_the_resident_method(self):
        """An unroutable result ends the resident method with an error."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_result(group_id=None))
                with pytest.raises(ValueError, match="without a group id"):
                    await asyncio.wait_for(resident, timeout=5)
                assert worker.buffer._buffered_groups() == 0
            finally:
                await worker.stop()

        asyncio.run(run())

    def test_inflight_limit_pauses_and_results_resume_issuing(self):
        """Issuing stops at the in-flight limit and resumes on results."""

        async def run():
            worker = self._make_worker(
                rollout_batch_size=2, max_inflight_groups=2, num_samples=8
            )
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                # In-flight at the limit; admission waits. The second
                # batch is already fetched (4 samples) but none of it is
                # issued yet.
                await asyncio.sleep(0.05)
                assert dataloader_channel._queue.empty()
                assert worker.buffer.num_samples_fetched == 4
                # A version update does not unblock admission.
                await worker.set_loaded_versions({0: 1, 1: 1})
                await asyncio.sleep(0.05)
                assert dataloader_channel._queue.empty()
                # A result frees in-flight capacity; issuing resumes.
                agent_output_channel.put(_result(group_id=0))
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                await asyncio.sleep(0.05)
                assert dataloader_channel._queue.empty()
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_training_bottleneck_keeps_total_within_the_buffer_cap(self):
        """Results arriving faster than releases keep inflight + buffered
        under the buffer cap, and a release re-issues exactly the missing
        amount.

        In-flight groups enter the buffer on completion, so admission
        counts them toward max_buffered_groups; the buffer size alone can
        never exceed it.
        """

        async def run():
            worker = _make_worker(
                rollout_batch_size=2,
                max_inflight_groups=8,
                max_buffered_groups=4,
                num_samples=64,
            )
            buffer = worker.buffer
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )

            def check_invariant():
                # Strict: admission runs before each issue, so the running
                # total only reaches the cap once an issue is in flight.
                assert buffer.inflight_groups() + buffer._buffered_groups() <= 4
                assert buffer._buffered_groups() <= 4

            try:
                # Training is the bottleneck: nothing is released while
                # the engine finishes every group it is given. Each
                # result frees in-flight capacity, so issuing runs ahead
                # of this loop until the in-flight + buffered total
                # reaches the cap: exactly four groups are issued.
                for _ in range(4):
                    request = await asyncio.wait_for(
                        dataloader_channel._queue.get(), timeout=5
                    )
                    check_invariant()
                    agent_output_channel.put(_result(group_id=request.group_ids[0]))
                    await asyncio.sleep(0.05)
                    check_invariant()
                # Total at the cap: admission is blocked by the buffer
                # condition and the buffer alone holds every group.
                assert buffer._admission_block_reason() == "buffer_full"
                assert buffer._buffered_groups() == 4
                assert buffer.inflight_groups() == 0
                await asyncio.sleep(0.05)
                assert dataloader_channel._queue.empty()

                # A release returns one training batch to the actor: two groups
                # leave, and exactly two are issued to top the total back
                # up to the cap.
                await worker.release_batch(version=0)
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [0, 1]
                refilled = [
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                await asyncio.sleep(0.05)
                assert [r.group_ids for r in refilled] == [[4], [5]]
                assert dataloader_channel._queue.empty()
                check_invariant()
                assert buffer.inflight_groups() == 2
                assert buffer._buffered_groups() == 2
                assert buffer._admission_block_reason() == "buffer_full"
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_stop_ends_the_resident_method(self):
        """stop() cancels the resident coroutines and returns normally."""

        async def run():
            worker = self._make_worker()
            resident = asyncio.create_task(
                worker.run_continuously(
                    _QueueChannel(), _QueueChannel(), _QueueChannel()
                )
            )
            await asyncio.sleep(0.05)
            assert not resident.done()
            await worker.stop()
            await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())


class TestDiscard:
    """Dropping a finished group returns its admission slot."""

    def test_drop_returns_the_admission_capacity(self):
        """After a drop the same number of prompts may be issued again."""
        buffer = _BufferFixture.make(max_inflight_groups=2)
        for _ in range(2):
            buffer.issue_group(0, None)
        assert buffer._admission_block_reason() == "inflight_limit"
        buffer.drop_group(0, "equal_reward", 1000, already_buffered=False)
        assert buffer._admission_block_reason() is None
        assert buffer.inflight_groups() == 1

    def test_drop_never_reissues_the_group(self):
        """A dropped group is not buffered and not released."""
        buffer = _BufferFixture.make(rollout_batch_size=2)
        first, second = (buffer.issue_group(sample, None)[0] for sample in range(2))
        buffer.drop_group(first, "stale", 1000, already_buffered=False)
        assert first not in _task_state(buffer, None)["buffer"]
        buffer.record_result(_result(second), _result(second).group_metadata())
        released = buffer.release_groups()
        assert [result.group_id for _, result in released] == [second]

    def test_discarded_group_record_takes_the_receive_path(self):
        """A DiscardedGroup from the agent loop wakes admission."""

        async def run():
            worker = _make_worker(rollout_batch_size=2)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(DiscardedGroup(group_id=0, reason="task_rule"))
                # The freed slot admits the next prompt (dataset sample 2).
                request = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                assert request.group_ids == [2]
                assert worker.buffer._buffered_groups() == 0
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_repeatedly_dropped_samples_are_counted(self):
        """The same dataset sample dropped twice enters the metric."""
        buffer = _BufferFixture.make(rollout_batch_size=4)
        for sample_idx in (3, 7, 3):
            group_id = buffer.issue_group(sample_idx, None)[0]
            buffer.drop_group(group_id, "stale", 1000, already_buffered=False)
        metrics = buffer.get_step_metrics()
        assert metrics["dropped_groups"] == 3
        assert metrics["dropped_stale"] == 3
        assert metrics["repeatedly_dropped_prompts"] == 1

    def test_drop_limit_raises_with_reason_counts(self):
        """Dropping over the limit between releases fails the resident."""
        buffer = _BufferFixture.make(rollout_batch_size=2)
        for group_id in (0, 1):
            buffer.issue_group(0, None)
            buffer.drop_group(group_id, "stale", 2, already_buffered=False)
        # Two drops sit at the limit; the third crosses it.
        buffer.issue_group(0, None)
        with pytest.raises(RuntimeError, match="stale: 3"):
            buffer.drop_group(2, "stale", 2, already_buffered=False)

    def test_drop_limit_resets_after_a_release(self):
        """A release clears the between-release drop window."""
        buffer = _BufferFixture.make(rollout_batch_size=2)
        first = buffer.issue_group(0, None)[0]
        buffer.drop_group(first, "stale", 1, already_buffered=False)
        for sample in (1, 2):
            group_id = buffer.issue_group(sample, None)[0]
            buffer.record_result(_result(group_id), _result(group_id).group_metadata())
        buffer.release_groups()
        # The window restarts at zero: one more drop stays under it.
        fourth = buffer.issue_group(3, None)[0]
        buffer.drop_group(fourth, "stale", 1, already_buffered=False)


class TestRejectEqualReward:
    """The equal-reward group filter in the receive path."""

    def test_reject_equal_flag_is_parsed_from_repo_shape(self):
        """The flag is read from down_sampling_config, RLinf's own shape."""
        cfg = _cfg(rollout_batch_size=2, reject_equal_reward=True)
        with mock.patch.object(Worker, "__init__", return_value=None):
            worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
        assert worker.reject_equal_reward is True

    def test_reject_equal_flag_defaults_to_off(self):
        """Without down_sampling the worker keeps every group."""
        cfg = _cfg(rollout_batch_size=2)
        with mock.patch.object(Worker, "__init__", return_value=None):
            worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
        assert worker.reject_equal_reward is False

    def test_reject_equal_flag_respects_master_switch(self):
        """A set sub-option with do_down_sampling off stays inert."""
        cfg = _cfg(rollout_batch_size=2)
        with open_dict(cfg.algorithm):
            cfg.algorithm.down_sampling = {
                "do_down_sampling": False,
                "down_sampling_config": {"reject_equal_reward": True},
            }
        with mock.patch.object(Worker, "__init__", return_value=None):
            worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
        assert worker.reject_equal_reward is False

    def test_all_equal_rewards_are_dropped(self):
        """A group whose trajectories share one reward never buffers."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, reject_equal_reward=True)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_result(group_id=0, rewards=[1.0, 1.0]))
                await asyncio.sleep(0.05)
                assert worker.buffer._buffered_groups() == 0
                assert _task_state(worker.buffer, None)["num_dropped_groups"] == {
                    "equal_reward": 1
                }
                # The freed slot admits the next prompt.
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_mixed_rewards_are_buffered(self):
        """A reward spread keeps the group."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, reject_equal_reward=True)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                # The admission issues one group; its result carries a
                # reward spread and buffers.
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_result(group_id=0, rewards=[0.0, 1.0]))
                await asyncio.sleep(0.05)
                assert _task_state(worker.buffer, None)["buffer"]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())


class TestStalenessDrops:
    """Receive-time first pass and release-time authoritative staleness."""

    def test_receive_time_pass_drops_over_stale_groups(self):
        """A group staler than what the actor has loaded is dropped."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, max_actor_accept_staleness=1)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                await worker.set_loaded_versions({0: 4, 1: 4})
                # version 4 loaded, earliest generate version 0: gap 4 > 1.
                agent_output_channel.put(_result(group_id=0, earliest_version=0))
                await asyncio.sleep(0.05)
                assert worker.buffer._buffered_groups() == 0
                assert _task_state(worker.buffer, None)["num_dropped_groups"] == {
                    "stale": 1
                }
                await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_release_time_check_is_authoritative(self):
        """A group fresh at receive time can still be dropped at release."""

        async def run():
            worker = _make_worker(
                rollout_batch_size=2,
                max_inflight_groups=3,
                max_buffered_groups=8,
                max_actor_accept_staleness=1,
                num_samples=16,
            )
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(3):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                # No versions loaded yet: the receive-time pass cannot
                # judge, so all three groups buffer.
                agent_output_channel.put(_result(group_id=0, earliest_version=0))
                agent_output_channel.put(_result(group_id=1, earliest_version=1))
                agent_output_channel.put(_result(group_id=2, earliest_version=1))
                await asyncio.sleep(0.05)
                assert set(_task_state(worker.buffer, None)["buffer"]) == {0, 1, 2}
                # The release batch runs under version 2: group 0
                # (earliest 0) is 2 versions stale, the others only 1.
                await worker.release_batch(version=2)
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [1, 2]
                assert _task_state(worker.buffer, None)["num_dropped_groups"] == {
                    "stale": 1
                }
                # The dropped group was already counted finished by
                # record_result; a release-time drop must not count it
                # twice: the three results account for all three groups
                # (two released, one dropped, none still buffered).
                task = _task_state(worker.buffer, None)
                assert task["num_finished_groups"] == 3
                assert len(task["buffer"]) == 0
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_release_waits_when_stale_drops_empty_the_batch(self):
        """A release emptied by stale drops stays pending for replacements."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, max_actor_accept_staleness=0)
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                for _ in range(2):
                    await asyncio.wait_for(dataloader_channel._queue.get(), timeout=5)
                agent_output_channel.put(_result(group_id=0, earliest_version=0))
                agent_output_channel.put(_result(group_id=1, earliest_version=0))
                await asyncio.sleep(0.05)
                await worker.release_batch(version=3)
                # Both groups are 3 versions stale under a threshold of
                # 0: dropped, nothing released yet.
                await asyncio.sleep(0.05)
                assert rollout_channel._queue.empty()
                assert worker.buffer.pending_release_version == 3
                # Fresh replacements arrive and the pending release goes
                # out under the original version.
                agent_output_channel.put(_result(group_id=2, earliest_version=3))
                agent_output_channel.put(_result(group_id=3, earliest_version=3))
                released = [
                    await asyncio.wait_for(rollout_channel._queue.get(), timeout=5)
                    for _ in range(2)
                ]
                assert [r.group_id for r in released] == [2, 3]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())


class TestIssuedRequestTaskName:
    """The task name the admission stamps on issued requests."""

    def test_issued_request_carries_task_name(self):
        """The admission stamps the configured task name on the request."""

        async def run():
            worker = _make_worker(rollout_batch_size=2, task_name="searchr1")
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                request = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                assert request.task_names == ["searchr1"]
                assert request.group_ids == [0]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_async_opd_routes_every_trajectory_in_a_prompt_group(self):
        class RoutedDataset(_ToyDataset):
            def __getitem__(self, idx):
                item = super().__getitem__(idx)
                item.meta = {"subject": ("math", "code")[idx % 2]}
                return item

        async def run():
            cfg = _cfg(
                rollout_batch_size=2, max_inflight_groups=2, max_buffered_groups=2
            )
            cfg.runner.execution_mode = "separate_async"
            cfg.algorithm.group_size = 2
            cfg.distillation = {
                "enabled": True,
                "teacher_key": "subject",
                "teacher_models": {
                    key: {"model_path": key} for key in ("math", "code")
                },
            }
            with mock.patch.object(Worker, "__init__", return_value=None):
                worker = RolloutBufferWorker(cfg, RoutedDataset())
            requests = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(_QueueChannel(), requests, _QueueChannel())
            )
            try:
                for key in ("math", "code"):
                    request = await asyncio.wait_for(requests._queue.get(), timeout=5)
                    contexts = request.sample_contexts[0]
                    assert len({ctx.sample_id for ctx in contexts}) == 2
                    assert {ctx.teacher_key for ctx in contexts} == {key}
                    assert {int(ctx.group_id, 16) for ctx in contexts} == set(
                        request.group_ids
                    )
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_task_name_and_limits_are_read_from_cfg(self):
        """The real __init__ reads agentloop.task_name and the buffer caps."""

        async def run():
            cfg = _cfg(
                rollout_batch_size=2,
                max_inflight_groups=3,
                max_buffered_groups=4,
                task_name="searchr1",
            )
            with mock.patch.object(Worker, "__init__", return_value=None):
                worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
            assert worker.task_name == "searchr1"
            assert worker.max_actor_accept_staleness is None
            assert worker.buffer.max_inflight_groups == 3
            assert worker.buffer.max_buffered_groups == 4
            dataloader_channel = _QueueChannel()
            agent_output_channel = _QueueChannel()
            rollout_channel = _QueueChannel()
            resident = asyncio.create_task(
                worker.run_continuously(
                    agent_output_channel, dataloader_channel, rollout_channel
                )
            )
            try:
                request = await asyncio.wait_for(
                    dataloader_channel._queue.get(), timeout=5
                )
                assert request.task_names == ["searchr1"]
            finally:
                await worker.stop()
                await asyncio.wait_for(resident, timeout=5)

        asyncio.run(run())

    def test_max_actor_accept_staleness_is_read_from_agentloop(self):
        """The staleness cap moved from algorithm to agentloop."""
        cfg = _cfg(rollout_batch_size=2, max_actor_accept_staleness=3)
        with mock.patch.object(Worker, "__init__", return_value=None):
            worker = RolloutBufferWorker(cfg, _ToyDataset(num_samples=8))
        assert worker.max_actor_accept_staleness == 3


def test_real_length_groups_keep_versions_through_buffer_release():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    buffer = RolloutBuffer(_cfg(rollout_batch_size=2), _ToyDataset(8))
    buffer.set_loaded_versions({0: 7})
    results = []
    for index, start in enumerate((5, 7, 8)):
        group_id, _ = buffer.issue_group(index, "searchr1")
        result = DynamicRolloutResult(
            num_sequence=2,
            group_size=1,
            idx_to_traj=[0, 0],
            input_ids=[[1, 2, 3], [1, 2, 3, 4, 5, 6]],
            prompt_lengths=[1, 4],
            response_lengths=[2, 2],
            is_end=[False, True],
            rewards=[1.0, 1.0],
            group_id=group_id,
            task_name="searchr1",
            version_start=[start, start + 1],
            version_end=[start, start + 2],
            advantages=[torch.ones(3), torch.ones(6)],
        )
        results.append(result)
        buffer.record_result(result, result.group_metadata())
    # The first group completed recently but started too far behind version 10.
    stale = buffer.stale_group_ids(
        buffer.tasks["searchr1"], version=10, max_staleness=3
    )
    assert stale == [results[0].group_id]
    buffer.drop_group(stale[0], "staleness", 100, True, task_name="searchr1")
    released = buffer.release_groups()
    assert len(released) == 2
    for (_, actual), expected in zip(released, results[1:], strict=True):
        assert actual is expected
        assert actual.task_name == "searchr1"
        assert actual.group_metadata().earliest_version == actual.version_start[0]
        assert list(map(len, actual.to_actor_batch()["advantages"])) == [3, 6]


class _TeacherDataset(_ToyDataset):
    def __init__(self, keys=("math", "tooluse")):
        super().__init__(len(keys))
        self.keys = keys
        self.fetched = []

    def route_metadata(self, idx):
        return {"subject": self.keys[idx]}

    def __getitem__(self, idx):
        self.fetched.append(idx)
        item = super().__getitem__(idx)
        item.meta = self.route_metadata(idx)
        return item


def _token_cfg(
    *,
    target=8,
    teachers=("math", "tooluse"),
    inflight=4,
    staleness=None,
    max_dropped=1000,
    shuffle=False,
    **token_settings,
):
    cfg = _cfg(
        max_inflight_groups=inflight,
        max_actor_accept_staleness=staleness,
        max_dropped_groups_per_step=max_dropped,
        shuffle=shuffle,
        task_name="reasoning",
    )
    del cfg.rollout_buffer.max_buffered_groups
    del cfg.data.rollout_batch_size
    cfg.runner.execution_mode = "separate_async"
    cfg.runner.max_steps = 5
    cfg.algorithm.group_size = 1
    cfg.algorithm.n_minibatches = 1
    cfg.algorithm.loss_agg_func = "token-mean"
    cfg.distillation = {
        "enabled": True,
        "teacher_key": "subject",
        "teacher_models": {key: {"model_path": key} for key in teachers},
        "distillation_loss": {"use_task_rewards": False},
    }
    cfg.rollout_buffer.token_batch = {
        "enabled": True,
        "target_tokens": target,
        "initial_tokens_per_group": 2,
        "inflight_estimate_factor": 1.0,
        "min_tokens_per_group_estimate": 1,
        **token_settings,
    }
    return cfg


def _token_worker(cfg, dataset=None, actor_dp_size=1):
    if dataset is None:
        dataset = _TeacherDataset()
    with mock.patch.object(Worker, "__init__", return_value=None):
        worker = RolloutBufferWorker(cfg, dataset, actor_dp_size)
    worker.log_info = mock.MagicMock()
    worker._rollout_channel = _QueueChannel()
    return worker


@asynccontextmanager
async def _token_pipeline(worker):
    outputs = _QueueChannel()
    requests = _QueueChannel()
    resident = asyncio.create_task(
        worker.run_continuously(outputs, requests, worker._rollout_channel)
    )
    try:
        yield outputs, requests
    finally:
        await worker.stop()
        await asyncio.wait_for(resident, timeout=5)


async def _take(channel):
    return await asyncio.wait_for(channel.get(async_op=True).async_wait(), timeout=5)


def _scored_turn(
    group_id, teacher, tokens, *, version=0, prompt=1, end=True, mask=None
):
    ids = list(range(prompt + tokens))
    return DynamicRolloutResult(
        group_id=group_id,
        group_size=1,
        num_sequence=1,
        idx_to_traj=[0],
        input_ids=[ids],
        prompt_lengths=[prompt],
        response_lengths=[tokens],
        is_end=[end],
        rollout_logprobs=[[-0.5] * tokens],
        version_start=[version] if version is not None else None,
        version_end=[version] if version is not None else None,
        teacher_targets=[
            TeacherTargets(
                request_id=f"{group_id}/{prompt}",
                teacher_key=teacher,
                model_fingerprint=teacher,
                target_format="sampled",
                student_policy_version=None,
                token_ids=torch.tensor(ids).unsqueeze(-1),
                logprobs=torch.full((len(ids), 1), -0.5),
                valid_mask=torch.tensor(
                    [False] * prompt + ([True] * tokens if mask is None else mask)
                ),
            )
        ],
    )


def _issue_token_group(worker, teacher, sample_idx=0):
    return worker.buffer.issue_group(sample_idx, worker.task_name, teacher_key=teacher)[
        0
    ]


def _stream(result, turn_index=0):
    return StreamedTurnResult(
        group_id=result.group_id, turn_index=turn_index, result=result
    )


def _request_teacher(request):
    return request.sample_contexts[0][0].teacher_key


class TestTokenBatch:
    def test_requires_explicit_actor_dp_size(self):
        cfg = _token_cfg()
        dataset = _TeacherDataset()
        error = r"Token-batch mode requires an explicit actor_dp_size >= 1, got None\."
        with pytest.raises(ValueError, match=error):
            RolloutBuffer(cfg, dataset)
        with (
            mock.patch.object(Worker, "__init__", return_value=None),
            pytest.raises(ValueError, match=error),
        ):
            RolloutBufferWorker(cfg, dataset)

    @pytest.mark.parametrize("tool_limit", [3, 4])
    def test_admission_uses_lowest_fill_ratio_and_shares_slots(self, tool_limit):
        async def run():
            dataset = _TeacherDataset()
            worker = _token_worker(
                _token_cfg(
                    teacher_ratios={"math": 3, "tooluse": 5},
                    max_buffered_tokens={"math": 4, "tooluse": 100},
                    max_inflight_groups={"math": 4, "tooluse": tool_limit},
                ),
                dataset,
            )
            assert dataset.fetched == []
            async with _token_pipeline(worker) as (outputs, requests):
                initial = [await _take(requests) for _ in range(4)]
                assert [_request_teacher(r) for r in initial] == [
                    "math",
                    "tooluse",
                    "tooluse",
                    "math",
                ]
                for request in initial:
                    context = request.sample_contexts[0][0]
                    assert request.group_ids == [int(context.group_id, 16)]
                    assert request.task_names == ["reasoning"]
                    assert (
                        worker.buffer.group_teachers[request.group_ids[0]]
                        == context.teacher_key
                    )
                await asyncio.sleep(0)
                assert dataset.fetched == [0, 1, 1, 0]
                assert (await worker.get_metrics())["admission_wait_inflight_limit"] > 0

                outputs.put(_scored_turn(initial[0].group_ids[0], "math", 4))
                outputs.put(
                    DiscardedGroup(group_id=initial[3].group_ids[0], reason="task_rule")
                )
                for _ in range(tool_limit - 2):
                    assert _request_teacher(await _take(requests)) == "tooluse"
                metrics = await worker.get_metrics()
                assert metrics["inflight_groups"] == tool_limit
                assert metrics["math/inflight_groups"] == 0
                assert metrics["math/buffered_tokens"] == 4
                assert metrics["dropped_task_rule"] == 1
                assert metrics["tooluse/inflight_groups"] == tool_limit
                assert requests._queue.empty()
                assert worker.buffer.num_samples_fetched == tool_limit + 2

        asyncio.run(run())

    def test_streaming_conserves_supply_and_short_group_refills_while_other_runs(self):
        async def run():
            worker = _token_worker(
                _token_cfg(
                    target=5,
                    teachers=("math",),
                    max_buffered_tokens=6,
                    initial_tokens_per_group=10,
                    inflight_estimate_factor=0.5,
                    ema_alpha=1.0,
                ),
                _ToyDataset(1),
            )
            async with _token_pipeline(worker) as (outputs, requests):
                first, straggler = [
                    (await _take(requests)).group_ids[0] for _ in range(2)
                ]
                before = await worker.get_metrics()
                assert before["math/est_inflight_tokens"] == 10
                outputs.put(
                    _stream(_scored_turn(first, "math", 3, mask=[False, True, False]))
                )
                await asyncio.sleep(0)
                mid = await worker.get_metrics()
                assert mid["math/buffered_tokens"] == 1
                assert mid["math/est_inflight_tokens"] == 9
                assert mid["math/inflight_groups"] == 2
                assert requests._queue.empty()

                outputs.put(GroupCompleted(group_id=first, num_emitted_turns=1))
                for _ in range(3):
                    await _take(requests)
                metrics = await worker.get_metrics()
                assert metrics["math/ema_tokens_per_group"] == 1
                assert metrics["math/inflight_groups"] == 4
                assert metrics["math/est_inflight_tokens"] == 2
                assert straggler in worker.buffer.group_teachers
                assert first not in worker.buffer.group_tasks
                outputs.put(_stream(_scored_turn(straggler, "math", 2)))
                await asyncio.sleep(0)
                metrics = await worker.get_metrics()
                assert metrics["math/buffered_tokens"] == 3
                assert metrics["math/est_inflight_tokens"] == 1.5

        asyncio.run(run())

    def test_empty_teacher_refills_while_actor_holds_full_budget(self):
        async def run():
            worker = _token_worker(
                _token_cfg(
                    target=4,
                    teachers=("math",),
                    max_buffered_tokens=4,
                    initial_tokens_per_group=100,
                    ema_alpha=0.1,
                ),
                _ToyDataset(1),
            )
            await worker.set_loaded_versions({0: 2, 1: 2})
            async with _token_pipeline(worker) as (outputs, requests):
                first = (await _take(requests)).group_ids[0]
                await worker.release_batch(version=2)
                outputs.put(_scored_turn(first, "math", 4, version=2))
                shard = await _take(worker._rollout_channel)
                assert [r.group_id for r in shard.results] == [first]
                second = (await _take(requests)).group_ids[0]
                state = worker.buffer.teacher_states["math"]
                assert state.training_tokens == 4
                assert state.active_group_emitted_tokens == {second: 0}
                assert state.ema_tokens_per_group > state.training_tokens
                await worker.set_loaded_versions({0: 3, 1: 2})
                assert state.training_tokens == 4
                await worker.set_loaded_versions({0: 3, 1: 3})
                assert state.training_tokens == 0

        asyncio.run(run())

    def test_one_sided_stale_turns_leave_slots_active_until_episode_ends(self):
        async def run():
            worker = _token_worker(
                _token_cfg(
                    inflight=2,
                    staleness=0,
                    max_dropped=4,
                    max_buffered_tokens=4,
                    max_inflight_groups={"math": 1, "tooluse": 2},
                    initial_tokens_per_group=4,
                )
            )
            await worker.set_loaded_versions({0: 3})
            async with _token_pipeline(worker) as (outputs, requests):
                math, tool = [(await _take(requests)).group_ids[0] for _ in range(2)]
                outputs.put(_scored_turn(tool, "tooluse", 4, version=3))
                await worker.release_batch(version=3)
                for i in range(4):
                    for turn_index in range(3):
                        outputs.put(_stream(_scored_turn(math, "math", 1), turn_index))
                    await asyncio.sleep(0)
                    assert worker.buffer.group_teachers == {math: "math"}
                    assert requests._queue.empty()
                    assert worker.buffer.teacher_states[
                        "math"
                    ].active_group_emitted_tokens == {math: 3}
                    outputs.put(
                        GroupCompleted(group_id=math, num_emitted_turns=3)
                        if i % 2 == 0
                        else DiscardedGroup(group_id=math, reason="task_rule")
                    )
                    request = await _take(requests)
                    assert _request_teacher(request) == "math"
                    math = request.group_ids[0]

                outputs.put(_scored_turn(math, "math", 4, version=3))
                shard = await _take(worker._rollout_channel)
                assert {r.group_id for r in shard.results} == {math, tool}
                metrics = await worker.get_metrics()
                assert metrics["dropped_groups"] == metrics["dropped_stale"] == 4
                assert metrics["repeatedly_dropped_prompts"] == 1
                assert worker.buffer.pending_release_version is None

        asyncio.run(run())

    @pytest.mark.parametrize("stale_tail", [False, True])
    def test_boundary_split_requeues_with_context_and_version(self, stale_tail):
        async def run():
            worker = _token_worker(
                _token_cfg(target=3, teachers=("math",), staleness=0)
            )
            await worker.set_loaded_versions({0: 0})
            first = _issue_token_group(worker, "math")
            later = _issue_token_group(worker, "math")
            turn = _scored_turn(first, "math", 8, mask=[True, False] + [True] * 6)
            worker._receive_token_message(turn)
            await worker.release_batch(version=0)
            head = (await _take(worker._rollout_channel)).results[0]
            state = worker.buffer.teacher_states["math"]
            group_id, metadata, tail = state.ready_queue[0]
            assert group_id == first and metadata.earliest_version == 0
            assert tail.input_ids == turn.input_ids
            assert tail.prompt_lengths == [5]
            assert head.input_ids == [turn.input_ids[0][:5]]
            assert head.total_valid_tokens() == 3 and tail.total_valid_tokens() == 4
            assert not tail.teacher_targets[0].valid_mask[:5].any()
            assert state.training_tokens == 3
            assert (await worker.get_metrics())["math/split_count"] == 1
            with pytest.raises(RuntimeError, match="finish the previous update"):
                await worker.release_batch(version=0)
            assert state.ready_queue[0][2] is tail
            await worker.finish_skipped_batch()
            assert state.training_tokens == 0
            version = int(stale_tail)
            worker._receive_token_message(
                _scored_turn(later, "math", 3, version=version)
            )
            await worker.release_batch(version=version)
            shard = await _take(worker._rollout_channel)
            assert [r.group_id for r in shard.results] == [
                later if stale_tail else first
            ]
            assert state.buffered_tokens == (0 if stale_tail else 4)
            metrics = await worker.get_metrics()
            assert metrics.get("dropped_stale", 0) == int(stale_tail)
            assert metrics["math/released_tokens"] == 3
            assert metrics["math/released_groups"] == 1
            assert (await worker.get_metrics())["math/released_tokens"] == 0

        asyncio.run(run())

    def test_boundary_split_uses_the_remaining_turns_sampling_version(self):
        async def run():
            worker = _token_worker(
                _token_cfg(target=3, teachers=("math",), staleness=1)
            )
            await worker.set_loaded_versions({0: 1})
            group_id = _issue_token_group(worker, "math")
            (result,) = DynamicRolloutResult.coalesce_by_group(
                [
                    _scored_turn(group_id, "math", 3, version=0, end=False),
                    _scored_turn(group_id, "math", 3, version=1, prompt=4),
                ]
            )
            worker._receive_token_message(result)

            await worker.release_batch(version=1)
            (head,) = worker._rollout_channel.get_nowait().results
            assert head.version_start == [0]

            await worker.set_loaded_versions({0: 2})
            await worker.release_batch(version=2)
            (tail,) = worker._rollout_channel.get_nowait().results
            assert tail.version_start == [1] and tail.total_valid_tokens() == 3
            assert (await worker.get_metrics()).get("dropped_stale", 0) == 0

        asyncio.run(run())

    @pytest.mark.parametrize("actor_dp_size", [2, 4])
    def test_coalesces_same_step_turns_and_balances_nonempty_shards(
        self, actor_dp_size
    ):
        async def run():
            worker = _token_worker(
                _token_cfg(target=8, teachers=("math",)), actor_dp_size=actor_dp_size
            )
            await worker.set_loaded_versions({0: 0})
            first = _issue_token_group(worker, "math")
            worker._receive_token_message(
                _stream(_scored_turn(first, "math", 2, prompt=4), 1)
            )
            worker._receive_token_message(
                _stream(_scored_turn(first, "math", 2, end=False))
            )
            for _ in range(2):
                group_id = _issue_token_group(worker, "math")
                worker._receive_token_message(
                    _scored_turn(group_id, "math", 2, prompt=2)
                )
            assert (await worker.get_metrics())["size"] == 3
            await worker.release_batch(version=0)
            shards = [
                await _take(worker._rollout_channel) for _ in range(actor_dp_size)
            ]
            assert all(
                isinstance(shard, RolloutBatchShard) and shard.results
                for shard in shards
            )
            assert worker._rollout_channel._queue.empty()
            results = [result for shard in shards for result in shard.results]
            assert sum(r.total_valid_tokens() for r in results) == 8
            first_group = [r for r in results if r.group_id == first]
            if actor_dp_size == 2:
                assert len(results) == 3
                assert len(first_group) == 1
                assert first_group[0].prompt_lengths == [1, 4]
                assert sorted(
                    sum(len(ids) for r in s.results for ids in r.input_ids)
                    for s in shards
                ) == [8, 9]
            else:
                assert len(results) == 4
                assert len(first_group) == 2
                assert all(r.total_valid_tokens() == 2 for r in results)
            metrics = await worker.get_metrics()
            assert metrics["batch_issue_versions"] == 1
            assert metrics["batch_oldest_issue_version_ratio"] == 1.0
            assert metrics["math/released_groups"] == 3
            assert metrics["math/inflight_groups"] == 1
            worker._receive_token_message(
                GroupCompleted(group_id=first, num_emitted_turns=2)
            )
            assert (await worker.get_metrics())["math/inflight_groups"] == 0

        asyncio.run(run())

    @pytest.mark.parametrize("rebalance", [False, True])
    def test_soft_ratio_borrows_and_repays_credit(self, rebalance):
        async def run():
            worker = _token_worker(
                _token_cfg(
                    target=10,
                    min_teacher_ratio_scale=0.5,
                    rebalance_credit=rebalance,
                    max_credit_ratio=0.5,
                )
            )

            def deliver(teacher, tokens):
                group_id = _issue_token_group(worker, teacher)
                worker._receive_token_message(_scored_turn(group_id, teacher, tokens))

            async def release():
                await worker.release_batch(version=0)
                shard = await _take(worker._rollout_channel)
                totals = {}
                for result in shard.results:
                    key = result.teacher_key()
                    totals[key] = totals.get(key, 0) + result.total_valid_tokens()
                return totals

            deliver("math", 1)
            deliver("tooluse", 9)
            assert not worker.buffer.can_release()
            deliver("math", 2)
            assert await release() == {"math": 3, "tooluse": 7}
            metrics = await worker.get_metrics()
            assert metrics["math/released_tokens"] == 3
            assert metrics["math/credit_tokens"] == (2 if rebalance else 0)
            assert metrics["tooluse/credit_tokens"] == (-2 if rebalance else 0)

            await worker.finish_skipped_batch()
            deliver("math", 7)
            deliver("tooluse", 3)
            assert await release() == (
                {"math": 7, "tooluse": 3} if rebalance else {"math": 5, "tooluse": 5}
            )
            metrics = await worker.get_metrics()
            assert (
                metrics["math/credit_tokens"] == metrics["tooluse/credit_tokens"] == 0
            )

        asyncio.run(run())

    @pytest.mark.parametrize(
        "updates",
        [
            [
                ((3, 4, 8), (3, 4, 8), (2, 1, -2)),
                ((7, 6, 3), (7, 6, 2), (0, 0, 1)),
                ((2, 6, 6), (2, 6, 7), (2, -1, -1)),
                ((7, 5, 5), (7, 4, 4), (0, 0, 0)),
            ],
            [
                ((7, 3, 5), (7, 3, 5), (-2, 2, 0)),
                ((4, 3, 9), (3, 3, 9), (0, 2, -2)),
                ((4, 7, 5), (5, 7, 3), (0, 0, 0)),
            ],
        ],
        ids=["trim-lowest-credit", "top-up-highest-credit"],
    )
    def test_soft_ratio_repays_three_teachers_in_credit_order(self, updates):
        async def run():
            teachers = ("math", "tooluse", "code")
            worker = _token_worker(
                _token_cfg(
                    target=15,
                    teachers=teachers,
                    min_teacher_ratio_scale=0.5,
                    rebalance_credit=True,
                    max_credit_ratio=0.4,
                ),
                _TeacherDataset(teachers),
            )
            for supply, allocations, credits in updates:
                for key, tokens in zip(teachers, supply, strict=True):
                    group_id = _issue_token_group(worker, key)
                    worker._receive_token_message(_scored_turn(group_id, key, tokens))
                await worker.release_batch(version=0)
                shard = worker._rollout_channel.get_nowait()
                assert (
                    sum(result.total_valid_tokens() for result in shard.results) == 15
                )
                metrics = await worker.get_metrics()
                assert (
                    tuple(metrics[f"{key}/released_tokens"] for key in teachers)
                    == allocations
                )
                assert (
                    tuple(metrics[f"{key}/credit_tokens"] for key in teachers)
                    == credits
                )
                await worker.finish_skipped_batch()

        asyncio.run(run())

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_checkpoint_restores_teacher_loaders_rng_counts_and_ledgers(
        self, tmp_path, num_workers
    ):
        cfg = _token_cfg(
            target=10,
            shuffle=True,
            ema_alpha=1,
            min_teacher_ratio_scale=0.5,
            rebalance_credit=True,
            max_credit_ratio=0.5,
        )
        cfg.data.num_workers = num_workers
        keys = ("math", "tooluse") * 5
        manifest = {"route_field": "subject", "models": {"math": {}, "tooluse": {}}}

        async def run():
            worker = _token_worker(cfg, _TeacherDataset(keys))
            for key, count in (("math", 6), ("tooluse", 3)):
                for _ in range(count):
                    await worker._next_teacher_batch(key)
            for key, tokens in (("math", 3), ("tooluse", 7)):
                group_id = _issue_token_group(worker, key)
                worker._receive_token_message(_scored_turn(group_id, key, tokens))
            await worker.release_batch(version=0)
            await worker.save_checkpoint(tmp_path, manifest)
            assert (tmp_path / "data.pt").is_file()
            assert not (tmp_path / "data.pt.tmp").exists()

            restored = _token_worker(cfg, _TeacherDataset(keys))
            with pytest.raises(ValueError, match="Teacher identities"):
                await restored.load_checkpoint(
                    tmp_path, 1, {**manifest, "route_field": "task"}
                )
            await restored.load_checkpoint(tmp_path, 1, manifest)
            assert restored.buffer.num_samples_fetched == 9
            assert (await restored.get_metrics())["size"] == 0
            for key, count, ema, credit in (("math", 6, 3, 2), ("tooluse", 3, 7, -2)):
                state = restored.buffer.teacher_states[key]
                old_state = worker.buffer.teacher_states[key]
                assert state.num_samples_fetched == count
                assert state.ema_tokens_per_group == ema
                assert state.credit_tokens == credit
                assert torch.equal(
                    state.dataloader.sampler.epoch_start_rng_state,
                    old_state.dataloader.sampler.epoch_start_rng_state,
                )
                for _ in range(12):
                    expected = await worker._next_teacher_batch(key)
                    actual = await restored._next_teacher_batch(key)
                    assert actual["idx"].tolist() == expected["idx"].tolist()

        asyncio.run(run())

    def test_partition_falls_back_to_dataset_item_metadata_and_wraps_in_order(self):
        class DatasetWithoutRouteMetadata(_ToyDataset):
            def __getitem__(self, idx):
                item = super().__getitem__(idx)
                item.meta = {"subject": ("math", "tooluse", "math")[idx]}
                return item

        async def run():
            worker = _token_worker(_token_cfg(), DatasetWithoutRouteMetadata(3))
            for key, expected in (("math", [0, 2, 0, 2, 0]), ("tooluse", [1] * 5)):
                actual = [
                    (await worker._next_teacher_batch(key))["idx"].item()
                    for _ in expected
                ]
                assert actual == expected
                assert worker.buffer.teacher_states[key].num_samples_fetched == 5

        asyncio.run(run())

    @pytest.mark.parametrize(
        "keys, error",
        [
            (("math",), "Teacher 'tooluse'.*found 0"),
            (("math", "unknown"), "sample 1.*subject.*unknown"),
        ],
    )
    def test_partition_rejects_missing_and_unknown_teachers(self, keys, error):
        with pytest.raises(ValueError, match=error):
            _token_worker(_token_cfg(), _TeacherDataset(keys))

    def test_receive_checks_envelope_teacher_scores_and_sampling_version(self):
        worker = _token_worker(_token_cfg(staleness=0))
        group_id = _issue_token_group(worker, "math")
        turn = _scored_turn(group_id, "math", 2)
        with pytest.raises(ValueError, match="unknown group id"):
            worker._receive_token_message(
                _stream(_scored_turn(group_id + 1, "math", 2))
            )
        with pytest.raises(
            ValueError, match="expected Teacher 'math', found 'tooluse'"
        ):
            worker._receive_token_message(_stream(_scored_turn(group_id, "tooluse", 2)))
        with pytest.raises(ValueError, match="sampling version"):
            worker._receive_token_message(
                _stream(_scored_turn(group_id, "math", 2, version=None))
            )
        turn.teacher_targets = None
        with pytest.raises(ValueError, match="scored Teacher target"):
            worker._receive_token_message(_stream(turn))
        worker._receive_token_message(
            _stream(_scored_turn(group_id, "math", 2, mask=[False, False]))
        )
        state = worker.buffer.teacher_states["math"]
        assert not state.ready_queue
        assert state.buffered_tokens == 0
        assert state.active_group_emitted_tokens == {group_id: 0}

    def test_distinct_stale_groups_count_toward_drop_limit(self):
        worker = _token_worker(_token_cfg(staleness=0, max_dropped=1))
        worker.buffer.set_loaded_versions({0: 1})
        first = _issue_token_group(worker, "math")
        second = _issue_token_group(worker, "math")
        worker._receive_token_message(_stream(_scored_turn(first, "math", 1)))
        worker._receive_token_message(
            GroupCompleted(group_id=first, num_emitted_turns=1)
        )
        with pytest.raises(RuntimeError, match="stale: 2"):
            worker._receive_token_message(_stream(_scored_turn(second, "math", 1)))
        assert worker.buffer.group_teachers == {second: "math"}

    def test_stale_completion_after_release_preserves_drop_budget(self):
        async def run():
            worker = _token_worker(
                _token_cfg(target=1, teachers=("math",), staleness=0, max_dropped=1)
            )
            await worker.set_loaded_versions({0: 0})
            stale = _issue_token_group(worker, "math")
            await worker.set_loaded_versions({0: 1})
            worker._receive_token_message(_stream(_scored_turn(stale, "math", 1)))
            assert (await worker.get_metrics())["dropped_stale"] == 1

            fresh = _issue_token_group(worker, "math")
            worker._receive_token_message(_scored_turn(fresh, "math", 1, version=1))
            await worker.release_batch(version=1)
            shard = await _take(worker._rollout_channel)
            assert [result.group_id for result in shard.results] == [fresh]

            worker._receive_token_message(
                GroupCompleted(group_id=stale, num_emitted_turns=1)
            )
            empty = _issue_token_group(worker, "math")
            worker._receive_token_message(
                GroupCompleted(group_id=empty, num_emitted_turns=0)
            )
            metrics = await worker.get_metrics()
            assert metrics["dropped_groups"] == metrics["dropped_empty_tokens"] == 1
            assert metrics["inflight_groups"] == 0

        asyncio.run(run())

    def test_pruning_another_turn_from_a_counted_group_wakes_admission(self):
        async def run():
            worker = _token_worker(
                _token_cfg(target=3, teachers=("math",), max_buffered_tokens=3)
            )
            group_id = _issue_token_group(worker, "math")
            worker._receive_token_message(_stream(_scored_turn(group_id, "math", 1)))
            worker._receive_token_message(
                _stream(_scored_turn(group_id, "math", 3, version=1), turn_index=1)
            )

            buffer = worker.buffer
            admission = asyncio.create_task(buffer.wait_for_admission_slot())
            await asyncio.sleep(0)
            assert buffer._ongoing_wait_reason == "buffer_full"
            buffer._prune_stale_turns(1, max_staleness=0, max_dropped=1)
            await asyncio.sleep(0)
            assert buffer._ongoing_wait_reason == "buffer_full"
            assert (await worker.get_metrics())["math/buffered_tokens"] == 3

            buffer._prune_stale_turns(2, max_staleness=0, max_dropped=1)
            assert await asyncio.wait_for(admission, timeout=5) == "math"
            metrics = await worker.get_metrics()
            assert metrics["math/buffered_tokens"] == 0
            assert metrics.get("dropped_stale", 0) == 0

        asyncio.run(run())

    def test_zero_token_completions_count_toward_drop_limit(self):
        async def run():
            worker = _token_worker(_token_cfg(max_dropped=1))
            first = _issue_token_group(worker, "math")
            worker._receive_token_message(
                GroupCompleted(group_id=first, num_emitted_turns=0)
            )
            second = _issue_token_group(worker, "math")
            with pytest.raises(
                RuntimeError, match="over the limit of 1.*empty_tokens: 2"
            ):
                worker._receive_token_message(
                    _scored_turn(second, "math", 1, mask=[False])
                )
            metrics = await worker.get_metrics()
            assert metrics["dropped_empty_tokens"] == 2
            assert metrics["inflight_groups"] == 0

        asyncio.run(run())

    @pytest.mark.parametrize("stale_at_receive", [True, False])
    def test_stale_turns_contribute_to_inflight_estimate_and_ema(
        self, stale_at_receive
    ):
        async def run():
            worker = _token_worker(
                _token_cfg(teachers=("math",), staleness=0, ema_alpha=1.0)
            )
            await worker.set_loaded_versions({0: int(stale_at_receive)})
            group_id = _issue_token_group(worker, "math")
            assert (await worker.get_metrics())["math/est_inflight_tokens"] == 2
            worker._receive_token_message(_stream(_scored_turn(group_id, "math", 1)))
            if not stale_at_receive:
                await worker.release_batch(version=1)
            metrics = await worker.get_metrics()
            assert metrics["math/est_inflight_tokens"] == 1
            assert metrics["math/buffered_tokens"] == 0
            assert metrics["dropped_stale"] == 1

            worker._receive_token_message(
                GroupCompleted(group_id=group_id, num_emitted_turns=1)
            )
            metrics = await worker.get_metrics()
            assert metrics["math/ema_tokens_per_group"] == 1
            assert metrics.get("dropped_empty_tokens", 0) == 0

        asyncio.run(run())

    def test_discard_purges_queued_turns_and_wakes_admission(self):
        async def run():
            worker = _token_worker(
                _token_cfg(target=2, teachers=("math",), max_buffered_tokens=3)
            )
            discarded = _issue_token_group(worker, "math")
            retained = _issue_token_group(worker, "math")
            worker._receive_token_message(_stream(_scored_turn(discarded, "math", 1)))
            worker._receive_token_message(_scored_turn(retained, "math", 2))
            worker._receive_token_message(
                _stream(_scored_turn(discarded, "math", 1, prompt=2), turn_index=1)
            )
            buffer = worker.buffer
            admission = asyncio.create_task(buffer.wait_for_admission_slot())
            await asyncio.sleep(0)
            assert buffer._ongoing_wait_reason == "buffer_full"

            worker._receive_token_message(
                DiscardedGroup(group_id=discarded, reason="task_rule")
            )
            assert await asyncio.wait_for(admission, timeout=5) == "math"
            metrics = await worker.get_metrics()
            assert metrics["math/buffered_tokens"] == 2
            assert metrics["size"] == 1
            assert metrics["dropped_task_rule"] == 1
            await worker.release_batch(version=0)
            (result,) = worker._rollout_channel.get_nowait().results
            assert result.group_id == retained

        asyncio.run(run())
