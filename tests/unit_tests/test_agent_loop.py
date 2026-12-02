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

"""Unit tests for the agent loop worker and the async agent runner.

Covers `run_agentloop_rollout_continuously` (stop exit, error propagation,
in-flight cancellation, metric records on the metric channel), the
multi-turn rollout's per-turn version collection, the loop's idle-time
accounting, and the runner's metric drain/aggregation. No Ray, sglang, or
Megatron is launched; the tests importing the runner or the Megatron actor
skip when those are absent.
"""

import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.agents.envscaler.agent_loop import EnvScalerAgentLoopWorker
from rlinf.data.schema import DiscardedGroup, DynamicRolloutResult
from rlinf.data.schema.distillation import (
    SampleContext,
    TeacherScoreRequest,
    TeacherTargets,
)
from rlinf.data.schema.reasoning_results import GroupCompleted, StreamedTurnResult
from rlinf.scheduler import Worker
from rlinf.workers.agent.agent_loop import (
    AgentLoopOutput,
    AgentLoopWorker,
    GroupDiscarded,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
    ReasoningDistillationWorker,
)
from rlinf.workers.teacher.backend import TeacherModelInfo, tokenizer_vocab_mapping
from rlinf.workers.teacher.client import TeacherEndpoint


def test_agent_output_keeps_positional_constructor_order():
    output = AgentLoopOutput([1], [2], "p", "r", [1])
    assert output.prompt_ids == [1]
    assert output.response_ids == [2]
    assert output.prompt_text == "p"
    assert output.response_text == "r"
    assert output.response_mask == [1]
    assert (
        output.teacher_targets
        is output.teacher_request
        is output.student_policy_version
        is None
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


def _make_worker() -> AgentLoopWorker:
    """An AgentLoopWorker with the loop state but no Worker init."""
    worker = AgentLoopWorker.__new__(AgentLoopWorker)
    worker.session_server_client = None
    worker._agentloop_task = None
    worker._agent_metric_channel = None
    worker._producer_error = None
    worker._inflight_groups = set()
    worker.log_error = mock.MagicMock()
    return worker


def _request(n_groups=1, group_size=2, group_ids=None, task_names=None):
    """A RolloutRequest double: n_groups (input_ids, answer) pairs."""
    return SimpleNamespace(
        input_ids=[[1, 2] for _ in range(n_groups)],
        answers=[f"a{i}" for i in range(n_groups)],
        n=group_size,
        group_ids=group_ids,
        task_names=task_names,
    )


def _make_group_worker(worker_cls=AgentLoopWorker):
    """A group-method worker: enough state to build one group result."""
    worker = worker_cls.__new__(worker_cls)
    worker.session_server_client = None
    worker.print_outputs = False
    worker.return_logprobs = False
    worker.cfg = OmegaConf.create(
        {
            "data": {
                "rollout_batch_size": 4,
                "shuffle": False,
                "num_workers": 0,
                "seed": 1,
                "max_prompt_length": 8,
            },
            "runner": {"seq_length": 16},
            "algorithm": {
                "group_size": 2,
                "max_num_gen_batches": 1,
            },
        }
    )
    return worker


async def _single_query_output(input_ids):
    """One finished single-turn trajectory for the base group method."""
    return AgentLoopOutput(
        prompt_ids=[1, 2],
        prompt_text="p",
        response_ids=[3],
        response_text="r",
        response_mask=None,
        response_logprobs=None,
        trace_prints=[],
    )


class _NullContext:
    """A context manager standing in for the worker timer."""

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class TestGetAgentMetrics:
    """Draining the metric channel: only the None bucket is aggregated."""

    @staticmethod
    def _make_runner():
        pytest.importorskip("megatron.core")
        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
        runner.agent_metric_channel = _QueueChannel()
        return runner

    def test_drains_and_aggregates(self):
        runner = self._make_runner()
        channel = runner.agent_metric_channel
        channel.put({"bucket": None, "metrics": {"__sum__/turns": 1}})
        channel.put({"bucket": None, "metrics": {"__sum__/turns": 2}})
        assert runner.get_agent_metrics() == {"turns": 3}

    def test_drain_empty_channel_returns_empty(self):
        runner = self._make_runner()
        assert runner.get_agent_metrics() == {}
        # Draining must clear the channel: the second call sees no records.
        runner.agent_metric_channel.put(
            {"bucket": None, "metrics": {"__sum__/turns": 1}}
        )
        assert runner.get_agent_metrics() == {"turns": 1}
        assert runner.get_agent_metrics() == {}

    def test_records_with_other_buckets_are_ignored(self):
        runner = self._make_runner()
        runner.agent_metric_channel.put({"bucket": 4, "metrics": {"__sum__/a": 1}})
        runner.agent_metric_channel.put({"bucket": None, "metrics": {"__sum__/a": 2}})
        assert runner.get_agent_metrics() == {"a": 2}


class TestRunAgentloopRolloutContinuously:
    """The continuous agent loop: stop, errors, in-flight cancellation."""

    def test_groups_run_and_metrics_reach_the_channel(self):
        """Groups run; each puts one {"bucket": None, "metrics": ...} record."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            out_channel = _QueueChannel()
            metric_channel = _QueueChannel()
            calls = []

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                calls.append((answer, group_size, task_name))
                return {"__sum__/turns": 1}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, out_channel, metric_channel
                )
            )
            in_channel.put(
                _request(n_groups=2, group_size=3, task_names=["searchr1", "searchr1"])
            )
            while metric_channel._queue.qsize() < 2:
                await asyncio.sleep(0.01)
            # Drain the records; empty-metric groups put nothing.
            records = [metric_channel.get_nowait() for _ in range(2)]
            assert all(record["bucket"] is None for record in records)
            assert [record["metrics"] for record in records] == [
                {"__sum__/turns": 1},
                {"__sum__/turns": 1},
            ]
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

            # Each group got its task name by index from the request.
            assert calls == [("a0", 3, "searchr1"), ("a1", 3, "searchr1")]

        asyncio.run(run())

    def test_stop_returns_the_loop_even_when_blocked_on_get(self):
        """stop() cancels the loop also while it waits on the channel get."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            await asyncio.sleep(0.05)
            assert not continuously.done()
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

        asyncio.run(run())

    def test_group_failure_is_reraised_by_the_loop(self):
        """A group failure logs and makes the loop raise the group's error."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            boom = RuntimeError("group exploded")

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                raise boom

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            in_channel.put(_request())
            try:
                await asyncio.wait_for(continuously, timeout=5)
                raise AssertionError("expected the continuous loop to raise")
            except RuntimeError as e:
                assert e is boom
            worker.log_error.assert_called_once()

        asyncio.run(run())

    def test_inflight_groups_cancelled_on_stop(self):
        """stop cancels in-flight groups instead of leaving them running."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            cancelled = asyncio.Event()

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
                return {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            in_channel.put(_request())
            await asyncio.sleep(0.05)
            assert worker.num_inflight_groups() == 1
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)
            await asyncio.wait_for(cancelled.wait(), timeout=5)

        asyncio.run(run())

    def test_empty_metrics_not_put(self):
        """A group returning None or {} puts no record on the channel."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            metric_channel = _QueueChannel()

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                return None if answer == "a0" else {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), metric_channel
                )
            )
            in_channel.put(_request(n_groups=2))
            await asyncio.sleep(0.05)
            assert metric_channel._queue.empty()
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

        asyncio.run(run())

    def test_group_ids_reach_the_group_tasks(self):
        """Each (input_ids, answer) pair gets its request's group id."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            out_channel = _QueueChannel()
            seen = []

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                seen.append((answer, group_id))
                return {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, out_channel, _QueueChannel()
                )
            )
            in_channel.put(_request(n_groups=2, group_ids=[7, 3]))
            while len(seen) < 2:
                await asyncio.sleep(0.01)
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

            assert seen == [("a0", 7), ("a1", 3)]

        asyncio.run(run())

    def test_requests_without_group_ids_pass_none(self):
        """Synchronous-style requests carry no group ids; groups get None."""

        async def run():
            worker = _make_worker()
            in_channel = _QueueChannel()
            seen = []

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                seen.append(group_id)
                return {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            in_channel.put(_request(n_groups=2))
            while len(seen) < 2:
                await asyncio.sleep(0.01)
            worker.stop()
            await asyncio.wait_for(continuously, timeout=5)

            assert seen == [None, None]

        asyncio.run(run())


class TestGroupDiscarded:
    """GroupDiscarded turns into a discard record; other errors stay fatal."""

    @staticmethod
    def _make_group_worker():
        from rlinf.workers.agent.agent_loop import AgentLoopWorker

        worker = AgentLoopWorker.__new__(AgentLoopWorker)
        worker.session_server_client = None
        worker.print_outputs = False
        worker.return_logprobs = False
        worker.cfg = OmegaConf.create(
            {
                "data": {
                    "rollout_batch_size": 4,
                    "shuffle": False,
                    "num_workers": 0,
                    "seed": 1,
                    "max_prompt_length": 8,
                },
                "runner": {"seq_length": 16},
                "algorithm": {
                    "group_size": 2,
                    "max_num_gen_batches": 1,
                },
            }
        )
        return worker

    def test_discard_puts_a_record_and_the_group_ends_normally(self):
        """A GroupDiscarded with a group id yields a DiscardedGroup."""

        async def run():
            worker = self._make_group_worker()
            out_channel = _QueueChannel()

            async def _query(input_ids):
                raise GroupDiscarded("reward_rule_failed")

            worker.run_one_query = _query
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
                group_id=9,
                task_name="searchr1",
            )
            record = out_channel.get_nowait()
            assert isinstance(record, DiscardedGroup)
            assert record.group_id == 9
            assert record.reason == "reward_rule_failed"

        asyncio.run(run())

    def test_discard_cancels_the_siblings(self):
        """A discarded trajectory cancels the group's remaining ones."""

        async def run():
            worker = self._make_group_worker()
            out_channel = _QueueChannel()
            cancelled = asyncio.Event()
            calls = 0

            async def _query(input_ids):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise GroupDiscarded("reward_rule_failed")
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

            worker.run_one_query = _query
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=3,
                output_channel=out_channel,
                group_id=4,
            )
            record = out_channel.get_nowait()
            assert record.group_id == 4
            assert cancelled.is_set()

        asyncio.run(run())

    def test_discard_without_group_id_is_fatal(self):
        """Synchronous callers get the exception, not a record."""

        async def run():
            worker = self._make_group_worker()
            out_channel = _QueueChannel()

            async def _query(input_ids):
                raise GroupDiscarded("reward_rule_failed")

            worker.run_one_query = _query
            try:
                await worker.run_agentloop_rollout_group(
                    input_ids=[1, 2],
                    answer="a",
                    group_size=2,
                    output_channel=out_channel,
                )
                raise AssertionError("expected the exception to propagate")
            except GroupDiscarded as e:
                assert e.reason == "reward_rule_failed"
            assert out_channel._queue.empty()

        asyncio.run(run())

    def test_other_errors_are_fatal(self):
        """A plain failure of one query ends the group with that error."""

        async def run():
            worker = self._make_group_worker()
            out_channel = _QueueChannel()
            boom = RuntimeError("tool call failed")

            async def _query(input_ids):
                raise boom

            worker.run_one_query = _query
            try:
                await worker.run_agentloop_rollout_group(
                    input_ids=[1, 2],
                    answer="a",
                    group_size=2,
                    output_channel=out_channel,
                    group_id=4,
                )
                raise AssertionError("expected the exception to propagate")
            except RuntimeError as e:
                assert e is boom
            assert out_channel._queue.empty()

        asyncio.run(run())


def test_envscaler_dapo_token_batch_keeps_scenarios_and_unique_eligible_math(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from examples.agent.envscaler.train_mopd import EnvScalerDAPODataset

    tokenizer_backend = Tokenizer(
        WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]")
    )
    tokenizer_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        eos_token="[EOS]",
        chat_template="{{ messages[0]['content'] }}",
    )
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "env": {
                    "environment_introduction": "Tool scenario",
                    "constraints_rules": [],
                }
            }
        )
    )
    scenarios = tmp_path / "scenarios.json"
    scenarios.write_text(
        json.dumps([{"env_id": "env", "task_id": task_id} for task_id in (1, 2, 3)])
    )
    math = tmp_path / "math.jsonl"
    math.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": [{"role": "user", "content": problem}],
                    "reward_model": {"ground_truth": answer},
                }
            )
            for problem, answer in (
                ("1 + 1", "2"),
                ("1 + 1", "2"),
                ("2 + 2", "4"),
                ("long " * 200, "filtered"),
            )
        )
    )
    cfg = OmegaConf.create(
        {
            "data": {
                "environment_path": str(metadata),
                "train_data_paths": [str(scenarios)],
                "math_data_path": str(math),
                "prompt_key": "prompt",
                "answer_key": "answer",
                "max_prompt_length": 128,
                "apply_chat_template": False,
                "filter_prompt_by_length": True,
                "shuffle": True,
            },
            "distillation": {"enabled": True},
            "rollout_buffer": {"token_batch": {"enabled": True}},
        }
    )

    dataset = EnvScalerDAPODataset(cfg, tokenizer)
    answers = {"tooluse": [], "math": []}
    for index in range(len(dataset)):
        row = dataset[index]
        answers[row.meta["data_source"]].append(row.answer)

    assert [answer["task_id"] for answer in answers["tooluse"]] == [1, 2, 3]
    assert answers["math"] == [["2"], ["4"]]


class TestRunnerConstruction:
    """The runner's placement requirement at construction."""

    def test_collocated_placement_rejected(self):
        """A non-disaggregated placement fails construction."""
        pytest.importorskip("megatron.core")
        from omegaconf import DictConfig

        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        placement = SimpleNamespace(is_disaggregated=False)
        cfg = DictConfig({"algorithm": {"recompute_logprobs": False}})
        try:
            AsyncAgentRunner(
                cfg,
                placement,
                train_dataset=None,
                val_dataset=None,
                rollout=None,
                inference=None,
                actor=None,
                reward=None,
                agent_loop=None,
                rollout_buffer=object(),
            )
            raise AssertionError("expected construction to fail")
        except AssertionError as e:
            assert "disaggregated" in str(e)


@pytest.mark.parametrize("mode", ["retract", "in_place"])
def test_request_dispatched_during_native_pause_uses_published_version(mode):
    pytest.importorskip("sglang")
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    async def run():
        worker = SGLangWorker.__new__(SGLangWorker)
        worker._is_model_instance_entry = True
        worker._session_server_enabled = False
        worker._backend = mock.AsyncMock()
        worker._backend.async_generate.return_value = {
            "output_ids": [1],
            "meta_info": {"finish_reason": {"type": "stop"}},
        }
        worker._dispatch_gate = asyncio.Event()
        worker._dispatch_gate.set()
        worker._sampling_params = {}
        worker._weight_version = 0
        worker._return_logprobs = False
        worker._student_topk_count = 0
        worker._mc_k = 1
        out = _QueueChannel()
        await worker.pause_generation(mode)
        task = asyncio.create_task(worker.generate_and_send(out, "query", [0]))
        await asyncio.sleep(0)
        worker._backend.async_generate.assert_not_awaited()
        await worker.sync_model_from_actor(version=1)
        await worker.continue_generation()
        await asyncio.wait_for(task, timeout=5)
        result = await out.get().async_wait()
        assert (result["version_start"], result["version_end"]) == (1, 1)

    asyncio.run(run())


def test_distillation_pg_rejects_per_request_min_new_tokens():
    pytest.importorskip("sglang")
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    async def run():
        worker = SGLangWorker.__new__(SGLangWorker)
        worker._is_model_instance_entry = True
        worker._distillation_pg = True
        worker._sampling_params = {"min_new_tokens": 0}
        worker._backend = mock.AsyncMock()
        worker.log_error = mock.Mock()
        out = _QueueChannel()
        await worker.generate_and_send(out, "query", [0], {"min_new_tokens": 2})
        result = await out.get().async_wait()
        assert "min_new_tokens=0" in result["error"]
        worker._backend.async_generate.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("flush_result", [False, None])
def test_retract_sync_requires_cache_flush_on_every_replica(flush_result):
    pytest.importorskip("sglang")
    from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightOutput
    from rlinf.hybrid_engines.sglang.common.sgl_scheduler import Scheduler
    from rlinf.hybrid_engines.sglang.common.tokenizer_manager import TokenizerManager
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.running_batch = SimpleNamespace(is_empty=lambda: True, reqs=[])
    scheduler.chunked_req = None
    scheduler.enable_overlap = False
    waiting = [object()]
    scheduler.waiting_queue = waiting
    scheduler.flush_cache = lambda: flush_result
    scheduler.tp_size = 1
    reply = scheduler._acknowledge_cache_sync("retract")
    assert scheduler.waiting_queue is waiting
    manager = TokenizerManager.__new__(TokenizerManager)
    manager.auto_create_handle_loop = lambda: None
    manager.sync_hf_weight_communicator = mock.AsyncMock(
        return_value=[SyncHFWeightOutput(), reply]
    )
    worker = SGLangWorker.__new__(SGLangWorker)
    worker._is_model_instance_entry = True
    worker._pause_mode = "retract"
    worker._weight_version = 0
    worker._backend = SimpleNamespace(
        sync_weights=lambda pause_mode: manager.sync_hf_weight()
    )
    with pytest.raises(RuntimeError, match="retract.*flush"):
        asyncio.run(worker.sync_model_from_actor(version=1))
    assert worker._weight_version == 0


def _check_tp_cache_ack(rank, rendezvous):
    import torch.distributed as dist

    from rlinf.hybrid_engines.sglang.common.sgl_scheduler import Scheduler

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.tp_size = 2
        scheduler.tp_cpu_group = dist.group.WORLD
        scheduler.running_batch = SimpleNamespace(is_empty=lambda: True, reqs=[])
        scheduler.chunked_req = None
        scheduler.enable_overlap = False
        scheduler.waiting_queue = []
        for failing_rank in (None, 0, 1):
            scheduler.flush_cache = lambda: rank != failing_rank
            reply = scheduler._acknowledge_cache_sync("retract")
            if failing_rank is None:
                assert reply.error is None
            else:
                assert f"TP rank {failing_rank}" in reply.error
    finally:
        dist.destroy_process_group()


def test_cache_ack_includes_nonleader_tp_rank(tmp_path):
    pytest.importorskip("sglang")
    import torch.multiprocessing as mp

    mp.spawn(_check_tp_cache_ack, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


class TestSyncWeightsInstanceSubset:
    """Weight syncs currently cover every rollout instance."""

    def test_instance_subset_rejected(self):
        """Passing instance ids fails: the actor pushes to all instances."""
        pytest.importorskip("megatron.core")
        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
        try:
            runner._sync_weights_for_instances(version=0, instance_ids={0})
            raise AssertionError("expected the sync to fail")
        except AssertionError as e:
            assert "subset" in str(e)


def _single_turn_output(
    version_start: int | None,
    version_end: int | None,
    not_training: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_ids=[1, 2],
        response_ids=[3],
        response_logprobs=[0.5],
        is_end=True,
        reward_score=0.0,
        extra_fields={"not_training": not_training},
        version_start=version_start,
        version_end=version_end,
    )


def _make_multi_worker():
    worker = MultiAgentLoopWorker.__new__(MultiAgentLoopWorker)
    worker.session_server_client = None
    worker.print_outputs = False
    worker.return_logprobs = True
    return worker


class TestGetRolloutResultVersions:
    """MultiAgentLoopWorker.get_rollout_result collects per-turn versions."""

    @staticmethod
    def _get_rollout_result(turns_per_task):
        worker = _make_multi_worker()
        task_results = [
            SimpleNamespace(single_turn_outputs=turns, trace_prints=[])
            for turns in turns_per_task
        ]
        return worker.get_rollout_result(
            task_results, None, None, None, extra_fields_train={}
        )

    def test_versions_written_and_aligned(self):
        result = self._get_rollout_result(
            [
                [
                    _single_turn_output(5, 5),
                    _single_turn_output(5, 6),
                ],
                [_single_turn_output(6, 6)],
            ]
        )
        assert result.version_start == [5, 5, 6]
        assert result.version_end == [5, 6, 6]
        assert len(result.version_start) == result.num_sequence

    def test_not_training_turns_skipped_stay_aligned(self):
        result = self._get_rollout_result(
            [
                [
                    _single_turn_output(5, 5),
                    _single_turn_output(None, None, not_training=True),
                    _single_turn_output(5, 6),
                ],
            ]
        )
        assert result.version_start == [5, 5]
        assert result.version_end == [5, 6]

    def test_no_versions_yields_none(self):
        result = self._get_rollout_result(
            [[_single_turn_output(None, None), _single_turn_output(None, None)]]
        )
        assert result.version_start is None
        assert result.version_end is None

    def test_mixed_versions_assert(self):
        with pytest.raises(AssertionError, match="mix"):
            self._get_rollout_result(
                [[_single_turn_output(5, 5), _single_turn_output(None, None)]]
            )


def test_reasoning_distillation_rewards_only_the_retained_prefix():
    pytest.importorskip("word2number")
    from rlinf.algorithms.distillation.config import build_distillation_plan
    from rlinf.algorithms.rewards.math.math_verifier import verify
    from rlinf.scheduler import Worker
    from rlinf.workers.teacher.scoring import RolloutTeacherScorer

    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning", "execution_mode": "separate_async"},
            "agentloop": {"print_outputs": False},
            "algorithm": {
                "recompute_logprobs": False,
                "sampling_params": {"temperature": 1.0},
            },
            "rollout": {"model": {"model_path": "student", "trust_remote_code": False}},
            "distillation": {
                "enabled": True,
                "teacher_models": {"default": {"model_path": "teacher"}},
                "distillation_loss": {"use_task_rewards": True, "mc_k": 2},
            },
            "reward": {"reward_type": "math", "reward_min_val": 0, "reward_max_val": 5},
        }
    )
    tokens = {2: "Working ", 3: r"\boxed{42}"}
    tokenizer = SimpleNamespace(
        decode=lambda ids, **kwargs: "".join(tokens.get(token, "") for token in ids)
    )
    with (
        mock.patch.object(Worker, "__init__"),
        mock.patch(
            "rlinf.workers.agent.agent_loop.hf_tokenizer", return_value=tokenizer
        ),
    ):
        worker = ReasoningDistillationWorker(cfg, placement=None)

    scorer = object.__new__(RolloutTeacherScorer)
    scorer.plan = build_distillation_plan(cfg)
    scorer.tokenizer = tokenizer
    scorer.vocab_size = 4
    scorer.fingerprint = "tokenizer"
    scorer.teacher_key = "default"
    scorer.client = SimpleNamespace(
        score=mock.AsyncMock(return_value=SimpleNamespace())
    )
    worker._teacher_scorer = scorer
    response = [2, 4, 3]
    mc_samples = [([token, 1], [-1.0, -2.0]) for token in response]
    worker.generate_input_channel = _QueueChannel()
    worker.generate_output_channel = _QueueChannel()
    worker.generate_output_channel.put(
        {
            "output_ids": response,
            "logprobs": [-1.0] * len(response),
            "mc_samples": mc_samples,
            "finish_reason": "stop",
            "version_start": 0,
            "version_end": 0,
        }
    )

    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        mock.patch.object(verify, "global_executor", executor),
    ):
        output = asyncio.run(worker._run_query_with_teacher([1], answer="42"))

    (turn,) = output.single_turn_outputs
    assert turn.reward_score == 0.0
    assert turn.response_ids == [2]
    assert turn.response_logprobs == [-1.0]
    assert turn.response_mc_samples == mc_samples[:1]
    assert turn.distillation_truncated is True
    assert turn.is_end is False


async def _sampled_teacher_reply(
    endpoint: TeacherEndpoint, request: TeacherScoreRequest, *, retry: bool
) -> TeacherTargets:
    return TeacherTargets(
        request_id=request.request_id,
        teacher_key=endpoint.teacher_key,
        model_fingerprint=endpoint.model_info.model_fingerprint,
        target_format="sampled",
        student_policy_version=None,
        token_ids=torch.tensor(request.input_ids).unsqueeze(-1),
        logprobs=torch.full((len(request.input_ids), 1), -0.5),
        valid_mask=torch.tensor(request.response_mask),
    )


@pytest.fixture
def make_streaming_worker(monkeypatch):
    def make(
        worker_cls=MultiAgentLoopWorker, *, enabled=True, score=_sampled_teacher_reply
    ):
        cfg = OmegaConf.create(
            {
                "runner": {
                    "task_type": "reasoning",
                    "execution_mode": "separate_async",
                    "seq_length": 16,
                },
                "data": {"environment_path": "scenarios"},
                "agentloop": {
                    "print_outputs": False,
                    "mode": "non_conversational",
                    "max_turns": 3,
                },
                "algorithm": {
                    "group_size": 1,
                    "recompute_logprobs": False,
                    "sampling_params": {"temperature": 1.0, "max_new_tokens": 4},
                },
                "rollout": {
                    "model": {"model_path": "student", "trust_remote_code": False}
                },
                "distillation": {
                    "enabled": True,
                    "teacher_models": {
                        key: {"model_path": key} for key in ("math", "tooluse")
                    },
                },
                "rollout_buffer": {"token_batch": {"enabled": enabled}},
            }
        )
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kwargs: " ".join(map(str, ids)),
            encode=lambda text, **kwargs: [1] * int(text),
            apply_chat_template=lambda messages, **kwargs: str(len(messages)),
            eos_token="<eos>",
            get_vocab=lambda: {str(token): token for token in range(8)},
            get_added_vocab=dict,
        )
        with (
            mock.patch.object(Worker, "__init__"),
            mock.patch(
                "rlinf.workers.agent.agent_loop.hf_tokenizer", return_value=tokenizer
            ),
        ):
            worker = worker_cls(cfg, placement=None)
        monkeypatch.setattr(
            "rlinf.workers.teacher.scoring.student_head_size", lambda cfg: 8
        )
        fingerprint, size = tokenizer_vocab_mapping(tokenizer, 8)
        info = TeacherModelInfo("teacher", "tokenizer", size, 16, fingerprint, size)
        worker.configure_teacher(
            [TeacherEndpoint(f"http://{key}", key, info) for key in ("math", "tooluse")]
        )
        monkeypatch.setattr(worker._teacher_scorer.client, "_score_endpoint", score)
        worker.session_server_client = None
        worker.generate_input_channel = _QueueChannel()
        worker.generate_output_channel = _QueueChannel()
        return worker

    return make


def _queue_student_reply(worker, token, version):
    worker.generate_output_channel.put(
        {
            "output_ids": [token],
            "logprobs": [-1.0],
            "finish_reason": "stop",
            "version_start": version,
            "version_end": version,
        }
    )


async def _get_stream_record(channel):
    return await asyncio.wait_for(channel.get(async_op=True).async_wait(), timeout=5)


def test_envscaler_streams_scored_turns_before_episode_ends(
    make_streaming_worker, monkeypatch
):
    async def run():
        loop = asyncio.get_running_loop()
        step_entered = asyncio.Event()
        episode_finished = asyncio.Event()
        release_step = Event()
        release_final_score = asyncio.Event()

        class Environment:
            task_items = [{"task_id": "scenario"}]

            def __init__(self, **kwargs):
                pass

            def reset(self, task_index):
                self.steps = 0
                return "initial", {"tools": []}

            def step(self, reply):
                self.steps += 1
                if self.steps == 1:
                    loop.call_soon_threadsafe(step_entered.set)
                    assert release_step.wait(timeout=5)
                return (
                    {"type": "user", "content": "next"},
                    1.0,
                    self.steps == 3,
                    False,
                    {},
                )

        class MetricsWorker(EnvScalerAgentLoopWorker):
            async def run_one_query(self, prompt_ids, answer):
                self.query_output = await super().run_one_query(prompt_ids, answer)
                episode_finished.set()
                return self.query_output

            def get_rollout_metrics(self, result):
                assert result.is_end == [False, False, True]
                assert result.rewards == [1.0] * 3
                assert result.total_valid_tokens() == 3
                return {"__sum__/turns": result.num_sequence}

        monkeypatch.setitem(
            sys.modules,
            "agent.system_prompt_util",
            SimpleNamespace(
                conversational_system_prompt="system",
                non_conversational_system_prompt="system",
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "envscaler_env",
            SimpleNamespace(
                EnvScalerConvRLEnv=Environment, EnvScalerNonConvRLEnv=Environment
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "envscaler_env.utils.parse_util",
            SimpleNamespace(
                parse_response=lambda text: (True, text),
                parse_action=lambda reply: (True, {"name": "chat_with_user"}),
            ),
        )

        async def score(endpoint, request, *, retry):
            if request.request_id == "episode/0":
                await step_entered.wait()
            if request.request_id == "episode/2":
                await release_final_score.wait()
            return await _sampled_teacher_reply(endpoint, request, retry=retry)

        worker = make_streaming_worker(MetricsWorker, score=score)
        output_channel = _QueueChannel()
        context = SampleContext("7", "episode", "tooluse", 1)
        for version, token in enumerate([2, 3, 4]):
            _queue_student_reply(worker, token, version)
        group = asyncio.create_task(
            worker.run_agentloop_rollout_group(
                [1],
                {"path": "tasks", "index": 0, "task_id": "scenario"},
                1,
                output_channel,
                group_id=7,
                task_name="tooluse",
                sample_contexts=[context],
            )
        )
        try:
            first = await _get_stream_record(output_channel)
            assert isinstance(first, StreamedTurnResult)
            assert (first.group_id, first.turn_index) == (7, 0)
            assert first.result.task_name == "tooluse"
            assert first.result.version_start == [0]
            assert first.result.teacher_targets[0].context == context
            assert first.result.total_valid_tokens() == 1
            assert worker.generate_input_channel._queue.qsize() == 1
            assert not episode_finished.is_set()
            release_step.set()
            second = await _get_stream_record(output_channel)
            assert isinstance(second, StreamedTurnResult) and second.turn_index == 1
            await asyncio.wait_for(episode_finished.wait(), timeout=5)
            assert not group.done() and output_channel._queue.empty()
            release_final_score.set()
            final = await _get_stream_record(output_channel)
            assert isinstance(final, StreamedTurnResult) and final.turn_index == 2
            assert final.result.rewards is None and final.result.is_end == [False]
            assert final.result.to_actor_batch()["teacher_valid_mask"][0].tolist() == [
                False
            ] * 6 + [True]
            assert await _get_stream_record(output_channel) == GroupCompleted(
                group_id=7, num_emitted_turns=3
            )
            assert await group == {"__sum__/turns": 3}
            assert all(
                turn.teacher_targets is None
                for turn in worker.query_output.single_turn_outputs
            )
        finally:
            release_step.set()
            group.cancel()
            await asyncio.gather(group, return_exceptions=True)

    asyncio.run(run())


def test_streaming_falls_back_to_finished_reasoning_turn(make_streaming_worker):
    async def run():
        worker = make_streaming_worker(ReasoningDistillationWorker)
        _queue_student_reply(worker, token=2, version=5)
        channel = _QueueChannel()
        context = SampleContext("9", "math-sample", "math", 0)
        assert (
            await worker.run_agentloop_rollout_group(
                [1],
                "answer",
                1,
                channel,
                group_id=9,
                task_name="math",
                sample_contexts=[context],
            )
            == {}
        )
        turn = channel.get_nowait()
        assert isinstance(turn, StreamedTurnResult)
        assert (turn.group_id, turn.turn_index) == (9, 0)
        assert turn.result.input_ids == [[1, 2]]
        assert turn.result.is_end == [True]
        assert turn.result.teacher_targets[0].request_id == "math-sample/0"
        assert channel.get_nowait() == GroupCompleted(group_id=9, num_emitted_turns=1)
        assert channel._queue.empty()

    asyncio.run(run())


@pytest.mark.parametrize("prefix", [[], [3]])
def test_streaming_truncates_oov_turn_and_skips_tainted_descendant(
    make_streaming_worker, prefix
):
    async def run():
        turns = [
            AgentLoopOutput([1], [2], response_logprobs=[-1.0]),
            AgentLoopOutput(
                [1, 2],
                prefix + [8, 4],
                response_logprobs=[-2.0, -3.0, -4.0][: len(prefix) + 2],
                is_end=True,
            ),
            AgentLoopOutput([1, 2, 3], [4], response_logprobs=[-1.0]),
        ]

        class DefaultLoopWorker(MultiAgentLoopWorker):
            async def pre_process_query(self, prompt_ids, answer):
                return prompt_ids, iter(turns)

            async def generate_llm_response(self, generate_context, *args):
                turn = next(generate_context)
                return turn is not turns[-1], turn.response_ids, "", turn

            async def generate_tool_response(self, *args):
                return True, [1]

            async def post_process_query(self, generate_context, output):
                return output

        worker = make_streaming_worker(DefaultLoopWorker)
        channel = _QueueChannel()
        context = SampleContext("3", "oov-sample", "tooluse", 1)
        await worker.run_agentloop_rollout_group(
            [1], "answer", 1, channel, group_id=3, sample_contexts=[context]
        )
        count = 1 + bool(prefix)
        streamed = [channel.get_nowait() for _ in range(count)]
        assert all(isinstance(turn, StreamedTurnResult) for turn in streamed)
        results = {turn.turn_index: turn.result for turn in streamed}
        assert set(results) == set(range(count))
        assert turns[1].distillation_truncated and not turns[1].is_end
        assert turns[1].response_ids == prefix
        if prefix:
            assert results[1].response_lengths == [1]
            assert results[1].rollout_logprobs == [[-2.0]]
            assert results[1].teacher_targets[0].valid_mask.tolist() == [
                False,
                False,
                True,
            ]
        else:
            assert turns[1].extra_fields["not_training"]
        assert turns[2].extra_fields["not_training"]
        assert channel.get_nowait() == GroupCompleted(
            group_id=3, num_emitted_turns=count
        )
        assert channel._queue.empty()

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure", ["discard", "cancel", "teacher", "teacher_during_query"]
)
def test_failed_streaming_group_cancels_pending_teacher_dispatch(
    make_streaming_worker, failure
):
    async def run():
        scoring_started = asyncio.Event()
        query_interrupted = asyncio.Event()
        pending = []

        async def score(endpoint, request, *, retry):
            if request.request_id == "episode/0":
                pending.append(asyncio.current_task())
                scoring_started.set()
                await asyncio.Future()
            raise RuntimeError("teacher failed")

        worker = make_streaming_worker(score=score)

        async def query(prompt_ids, answer):
            first = AgentLoopOutput(prompt_ids, [2], response_logprobs=[-1.0])
            await worker.emit_turn(first)
            await scoring_started.wait()
            if failure == "discard":
                raise GroupDiscarded("scenario failed")
            if failure == "cancel":
                await asyncio.Future()
            second = AgentLoopOutput([1, 2], [3], response_logprobs=[-1.0])
            if failure == "teacher_during_query":
                await worker.emit_turn(second)
                try:
                    await asyncio.Future()
                finally:
                    query_interrupted.set()
            return MultiAgentLoopOutput([first, second])

        worker.run_one_query = query
        channel = _QueueChannel()
        context = SampleContext("7", "episode", "tooluse", 1)
        group = asyncio.create_task(
            worker.run_agentloop_rollout_group(
                [1], "answer", 1, channel, group_id=7, sample_contexts=[context]
            )
        )
        try:
            await asyncio.wait_for(scoring_started.wait(), timeout=5)
            if failure == "discard":
                assert await asyncio.wait_for(group, timeout=5) == {}
                assert channel.get_nowait() == DiscardedGroup(
                    group_id=7, reason="scenario failed"
                )
            elif failure == "cancel":
                group.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(group, timeout=5)
            else:
                with pytest.raises(RuntimeError, match="teacher failed"):
                    await asyncio.wait_for(group, timeout=5)
                if failure == "teacher_during_query":
                    assert query_interrupted.is_set()
            assert len(pending) == 1 and pending[0].cancelled()
            worker._teacher_scorer.client.begin_step()
            assert channel._queue.empty()
        finally:
            group.cancel()
            await asyncio.gather(group, return_exceptions=True)
            await worker.close_teacher()

    asyncio.run(run())


@pytest.mark.parametrize(("enabled", "group_id"), [(False, 7), (True, None)])
def test_turn_emission_is_inactive_without_streaming_group(
    make_streaming_worker, enabled, group_id
):
    async def run():
        worker = make_streaming_worker(enabled=enabled)
        channel = _QueueChannel()

        async def query(prompt_ids, answer):
            turn = AgentLoopOutput(
                prompt_ids, [2], response_logprobs=[-1.0], reward_score=1.0, is_end=True
            )
            await worker.emit_turn(turn)
            assert turn.teacher_targets is None
            assert channel._queue.empty()
            return MultiAgentLoopOutput([turn])

        worker.run_one_query = query
        context = SampleContext("7", "episode", "tooluse", 1)
        assert (
            await worker.run_agentloop_rollout_group(
                [1], "answer", 1, channel, group_id=group_id, sample_contexts=[context]
            )
            == {}
        )
        result = channel.get_nowait()
        assert isinstance(result, DynamicRolloutResult)
        assert result.group_id == group_id
        assert result.rewards == [1.0] and result.is_end == [True]
        assert result.total_valid_tokens() == 1
        assert channel._queue.empty()

    asyncio.run(run())


@pytest.mark.parametrize("agent", ["envscaler", "searchr1"])
def test_pack_traj_batch_skips_nontraining_turn_indices(agent):
    if agent == "envscaler":
        from rlinf.agents.envscaler.agent_loop import EnvScalerAgentLoopWorker

        worker_cls = EnvScalerAgentLoopWorker
    else:
        pytest.importorskip("word2number")
        from rlinf.agents.searchr1.searchr1_agent_loop import Searchr1AgentLoopWorker

        worker_cls = Searchr1AgentLoopWorker

    worker = _make_group_worker(worker_cls)
    worker.is_eval = False
    task_results = [
        MultiAgentLoopOutput(
            [
                AgentLoopOutput([1], [2], reward_score=0.0),
                AgentLoopOutput([1, 2], [3], extra_fields={"not_training": True}),
                AgentLoopOutput([1, 2, 3], [4], reward_score=0.0),
            ]
        )
    ]
    extra_fields = worker.gen_extra_fields(task_results, answer={})
    result = worker.get_rollout_result(task_results, *extra_fields)
    assert result.num_sequence == 2
    assert len(result.extra_fields_train["idx_to_sub_traj"]) == result.num_sequence

    batch = result.to_actor_batch()
    merged = DynamicRolloutResult.merge_batches(
        [batch, batch], group_size=result.group_size
    )
    packed = DynamicRolloutResult.pack_traj_batch({}, merged)
    assert packed["idx_to_traj"] == [0, 1]
    assert packed["extra:idx_to_sub_traj"].tolist() == [0, 0]


class TestIdleStats:
    """The continuous agent loop's idle-time accounting."""

    @staticmethod
    def _make_worker():
        worker = AgentLoopWorker.__new__(AgentLoopWorker)
        worker.session_server_client = None
        worker._agentloop_task = None
        worker._agent_metric_channel = None
        worker._producer_error = None
        worker._inflight_groups = set()
        worker.log_error = mock.MagicMock()
        return worker

    def test_idle_window_and_reset(self):
        worker = self._make_worker()
        worker._idle_seconds = 0.0
        worker._idle_window_start = 100.0
        worker._idle_since = 100.0

        with mock.patch(
            "rlinf.workers.agent.agent_loop.time.monotonic",
            side_effect=[104.0, 106.0],
        ):
            # pop_idle_stats reads the clock twice: once for the window end,
            # once as the new window start.
            idle, window = worker.pop_idle_stats()
            assert idle == 4.0
            assert window == 4.0
            # A second pop on an ongoing idle segment counts up to the call.
            idle, window = worker.pop_idle_stats()
            assert idle == 2.0
            assert window == 2.0

    def test_busy_time_not_counted_as_idle(self):
        worker = self._make_worker()
        worker._idle_seconds = 0.0
        worker._idle_window_start = 100.0
        worker._idle_since = None

        with mock.patch(
            "rlinf.workers.agent.agent_loop.time.monotonic", return_value=105.0
        ):
            idle, window = worker.pop_idle_stats()
            assert idle == 0.0
            assert window == 5.0

    def test_transitions_accumulate_idle_between_groups(self):
        async def run():
            worker = self._make_worker()
            in_channel = _QueueChannel()
            started = asyncio.Event()
            release = asyncio.Event()

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id,
                task_name=None,
            ):
                started.set()
                await release.wait()
                return {}

            worker.run_agentloop_rollout_group = _group
            continuously = asyncio.create_task(
                worker.run_agentloop_rollout_continuously(
                    in_channel, _QueueChannel(), _QueueChannel()
                )
            )
            # The loop is idle from the method start until the request
            # arrives and the group task is registered.
            in_channel.put(_request())
            await started.wait()
            with mock.patch(
                "rlinf.workers.agent.agent_loop.time.monotonic", return_value=100.0
            ):
                idle, _ = worker.pop_idle_stats()
            assert idle > 0.0
            release.set()
            await asyncio.wait_for(continuously, timeout=5)

        asyncio.run(run())


class TestGroupIdPassthrough:
    """The group id stamped by the agent loop group methods."""

    def test_group_id_written_onto_the_result(self):
        """run_agentloop_rollout_group stamps group_id on the result."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            worker.run_one_query = _single_query_output
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
                group_id=9,
            )
            result = out_channel.get_nowait()
            assert result.group_id == 9

        asyncio.run(run())

    def test_results_without_group_id_stay_none(self):
        """The synchronous path leaves group_id at its None default."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            worker.run_one_query = _single_query_output
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
            )
            result = out_channel.get_nowait()
            assert result.group_id is None

        asyncio.run(run())


class TestTaskNamePassthrough:
    """The task name stamped by the agent loop group methods."""

    def test_task_name_written_onto_the_result(self):
        """run_agentloop_rollout_group stamps task_name on the result."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            worker.run_one_query = _single_query_output
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
                group_id=9,
                task_name="searchr1",
            )
            result = out_channel.get_nowait()
            assert result.task_name == "searchr1"

        asyncio.run(run())

    def test_synchronous_path_leaves_task_name_none(self):
        """Without a group id the task name stays at its None default."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            worker.run_one_query = _single_query_output
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
            )
            result = out_channel.get_nowait()
            assert result.task_name is None

        asyncio.run(run())

    def test_multi_group_method_writes_task_name(self):
        """MultiAgentLoopWorker.run_agentloop_rollout_group stamps it too."""

        async def run():
            worker = _make_group_worker(MultiAgentLoopWorker)
            worker.return_logprobs = True
            worker.extra_keys_turn = None
            worker.extra_keys_traj = None
            worker.is_eval = False
            out_channel = _QueueChannel()

            async def _query(input_ids, answer=None):
                return SimpleNamespace(
                    single_turn_outputs=[_single_turn_output(None, None)],
                    trace_prints=[],
                    extra_fields={},
                )

            worker.run_one_query = _query
            await worker.run_agentloop_rollout_group(
                input_ids=[1, 2],
                answer="a",
                group_size=2,
                output_channel=out_channel,
                group_id=5,
                task_name="searchr1",
            )
            result = out_channel.get_nowait()
            assert result.task_name == "searchr1"

        asyncio.run(run())

    def test_synchronous_rollout_passes_no_task_name(self):
        """run_agentloop_rollout calls groups without a task name."""

        async def run():
            worker = _make_group_worker()
            out_channel = _QueueChannel()
            request = _request(n_groups=2)
            # The synchronous path reads the request from a plain get().
            in_channel = SimpleNamespace(get=lambda key=None, async_op=False: request)
            seen = []

            async def _group(
                input_ids,
                answer,
                group_size,
                output_channel,
                group_id=None,
                task_name=None,
            ):
                seen.append((group_id, task_name))
                return {}

            worker.run_agentloop_rollout_group = _group
            worker.worker_timer = lambda: _NullContext()
            await worker.run_agentloop_rollout(in_channel, out_channel)
            assert seen == [(None, None), (None, None)]

        asyncio.run(run())
