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

"""Distillation values, gradients, masking and distributed normalization."""

import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from math import log
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from rlinf.algorithms.distillation.config import (
    DistillationLossConfig,
    DistillationPlan,
    TokenBatchConfig,
    build_distillation_plan,
    build_token_batch_config,
)
from rlinf.algorithms.distillation.fsdp import compute_distribution_loss
from rlinf.algorithms.distillation.losses import (
    DistillationForwardOutput,
    DistillationReductionContext,
    combine_distillation_and_task_loss,
    compute_distillation_loss,
    compute_distillation_pg_tokens,
    compute_distillation_tokens,
)
from rlinf.algorithms.distillation.megatron import (
    compute_vocab_parallel_distribution_loss,
    select_vocab_parallel_topk,
)
from rlinf.algorithms.losses import (
    compute_ppo_actor_loss,
    compute_ppo_actor_loss_tokens,
)
from rlinf.data.schema.distillation import (
    SampleContext,
    TeacherTargets,
    teacher_targets_to_batch,
)
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupCompleted,
    RolloutBatchShard,
    StreamedTurnResult,
)

MODES = (
    "forward_kl_topk",
    "forward_kl_topk_tail",
    "reverse_kl_topk",
    "reverse_kl_topk_tail",
)


def reference(logits, teacher, ids, mode, eps=1e-6):
    """Explicit probability distributions independent of the production kernels."""
    logq = logits.log_softmax(-1)
    logp = teacher.detach().log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    if ids is not None:
        outside = torch.ones_like(p, dtype=torch.bool).scatter(-1, ids, False)
        pt = p.masked_fill(~outside, 0).sum(-1)
        qt = q.masked_fill(~outside, 0).sum(-1)
        p, q = p.gather(-1, ids), q.gather(-1, ids)
        logp, logq = logp.gather(-1, ids), logq.gather(-1, ids)
    reverse = mode.startswith("reverse")
    loss = (q * (logq - logp) if reverse else p * (logp - logq)).sum(-1)
    if ids is not None and ids.shape[-1] < logits.shape[-1] and mode.endswith("_tail"):
        loss = loss + (
            qt * (qt.log() - pt.clamp_min(eps).log())
            if reverse
            else pt * (pt.log() - qt.clamp_min(eps).log())
        )
    return loss.clamp_min(0) if mode == "forward_kl_topk" else loss


def _check_unequal_output_heads(rank):
    effective, shard_width = 3, 4
    mask = torch.tensor([[True, False]])
    padding_logits = torch.tensor([[1.0, -1.2, 0.2, 0.9, 0.5]], dtype=torch.float64)
    lo, hi = rank * shard_width, (rank + 1) * shard_width
    for teacher_head, student_head in ((3, 3), (3, 4), (4, 3), (4, 5)):
        p = torch.tensor(
            [0.25, 0.2, 0.45, 0.1] if teacher_head > effective else [0.25, 0.2, 0.55],
            dtype=torch.float64,
        )
        logp = p.log().expand(1, 2, teacher_head)
        p_tail = logp[..., effective:].logsumexp(-1)
        for direction in ("forward", "reverse"):
            expected_z = padding_logits[..., :student_head].expand(1, 2, -1).clone()
            expected_z.requires_grad_()
            logq = expected_z.log_softmax(-1)
            q_tail = logq[..., effective:].logsumexp(-1)
            a, b = (logp, logq) if direction == "forward" else (logq, logp)
            at, bt = (p_tail, q_tail) if direction == "forward" else (q_tail, p_tail)
            a, b = a[..., :effective], b[..., :effective]
            tail = at.exp() * (
                at.masked_fill(at.isneginf(), 0)
                - bt.masked_fill(bt.isneginf(), log(1e-6))
            )
            expected = torch.where(mask, (a.exp() * (a - b)).sum(-1) + tail, 0)
            expected_grad = torch.autograd.grad(expected.sum(), expected_z)[0].float()
            for k in (-1, effective):
                config = DistillationLossConfig(
                    loss_mode=direction + "_kl_topk_tail",
                    topk=k,
                    topk_source="student",
                    use_policy_gradient=False,
                )
                ids = None if k == -1 else torch.tensor([2, 0, 1]).expand(1, 2, -1)
                target = logp[..., :effective].float()
                local_target = (
                    torch.nn.functional.pad(target, (0, 2 * shard_width - effective))[
                        ..., lo:hi
                    ]
                    if ids is None
                    else target.gather(-1, ids)
                )
                z = expected_z.detach().float().requires_grad_()
                local = torch.nn.functional.pad(
                    z.detach(), (0, 2 * shard_width - student_head), value=200
                )[..., lo:hi].requires_grad_()
                fsdp = compute_distribution_loss(
                    z,
                    ids,
                    target if ids is None else local_target,
                    config,
                    valid_mask=mask,
                    effective_vocab_size=effective,
                    teacher_padding_logprob=p_tail.float(),
                )
                tp = compute_vocab_parallel_distribution_loss(
                    local,
                    ids,
                    local_target,
                    vocab_start=lo,
                    vocab_end=hi,
                    vocab_size=student_head,
                    tp_group=dist.group.WORLD,
                    config=config,
                    valid_mask=mask,
                    effective_vocab_size=effective,
                    teacher_padding_logprob=p_tail.float(),
                )
                for output in (fsdp, tp):
                    torch.testing.assert_close(
                        output.distribution_losses, expected.float()
                    )
                    torch.testing.assert_close(
                        output.tail_loss, torch.where(mask, tail, 0).float()
                    )
                torch.testing.assert_close(
                    torch.autograd.grad(fsdp.distribution_losses.sum(), z)[0],
                    expected_grad,
                )
                torch.testing.assert_close(
                    torch.autograd.grad(tp.distribution_losses.sum(), local)[0],
                    torch.nn.functional.pad(
                        expected_grad, (0, 2 * shard_width - student_head)
                    )[..., lo:hi],
                )


def _tp_process(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        _check_unequal_output_heads(rank)
        torch.manual_seed(29)
        original = torch.randn(2, 3, 7)
        for tied in (False, True):
            scores = torch.ones_like(original) if tied else original
            shard = torch.nn.functional.pad(scores, (0, 1), value=100)[
                ..., rank * 4 : (rank + 1) * 4
            ]
            for k in (1, 5, 7):
                selected = select_vocab_parallel_topk(shard, k, 7, dist.group.WORLD)
                expected_ids = scores.argsort(dim=-1, descending=True, stable=True)[
                    ..., :k
                ]
                torch.testing.assert_close(selected, expected_ids)
        teacher = torch.randn_like(original)
        mask = torch.tensor([[True, False, True], [True, True, False]])
        from rlinf.algorithms.distillation.losses import compute_mc_pg_tokens

        mc = DistillationLossConfig(loss_mode="k1", mc_k=3)
        ids = torch.tensor([0, 4, 4]).expand(2, 3, 3)
        t = teacher.log_softmax(-1).gather(-1, ids)
        behavior = original.log_softmax(-1).gather(-1, ids) - 0.1
        dense = original.clone().requires_grad_()
        expected = compute_mc_pg_tokens(
            dense.log_softmax(-1).gather(-1, ids), behavior, t, mask, mc
        )
        shard = (
            torch.nn.functional.pad(original, (0, 1), value=100)[
                ..., rank * 4 : (rank + 1) * 4
            ]
            .clone()
            .requires_grad_()
        )
        actual = compute_vocab_parallel_distribution_loss(
            shard,
            ids,
            t,
            vocab_start=rank * 4,
            vocab_end=(rank + 1) * 4,
            vocab_size=7,
            tp_group=dist.group.WORLD,
            config=mc,
            valid_mask=mask,
            behavior_logprobs=behavior,
        ).distribution_losses
        torch.testing.assert_close(actual, expected)
        expected.sum().backward()
        actual.sum().backward()
        torch.testing.assert_close(
            shard.grad,
            torch.nn.functional.pad(dense.grad, (0, 1))[..., rank * 4 : (rank + 1) * 4],
        )
        for mode in MODES:
            for k in (3, -1):
                config = DistillationLossConfig(
                    loss_mode=mode,
                    use_policy_gradient=False,
                    topk_source="student",
                    topk=k,
                )
                ids = original.argsort(-1, descending=True)[..., :k] if k > 0 else None
                expected_z = original.clone().requires_grad_()
                expected = torch.where(
                    mask, reference(expected_z, teacher, ids, mode), 0
                )
                expected.sum().backward()
                local_z = (
                    torch.nn.functional.pad(original, (0, 1), value=100)[
                        ..., rank * 4 : (rank + 1) * 4
                    ]
                    .clone()
                    .requires_grad_()
                )
                logp = teacher.log_softmax(-1)
                targets = (
                    logp.gather(-1, ids)
                    if ids is not None
                    else torch.nn.functional.pad(logp, (0, 1))[
                        ..., rank * 4 : (rank + 1) * 4
                    ]
                )
                actual = compute_vocab_parallel_distribution_loss(
                    local_z,
                    ids,
                    targets,
                    vocab_start=rank * 4,
                    vocab_end=(rank + 1) * 4,
                    vocab_size=7,
                    tp_group=dist.group.WORLD,
                    config=config,
                    valid_mask=mask,
                )
                actual.distribution_losses.sum().backward()
                torch.testing.assert_close(
                    actual.distribution_losses, expected, atol=2e-6, rtol=2e-5
                )
                expected_grad = torch.nn.functional.pad(expected_z.grad, (0, 1))[
                    ..., rank * 4 : (rank + 1) * 4
                ]
                torch.testing.assert_close(
                    local_z.grad, expected_grad, atol=2e-6, rtol=2e-5
                )
    finally:
        dist.destroy_process_group()


def _empty_rank_process(rank, path):
    from unittest.mock import patch

    from rlinf.data.schema.distillation import TeacherScoreRequest
    from rlinf.data.schema.reasoning_results import RolloutResult
    from rlinf.scheduler import Worker
    from rlinf.utils.down_sampling import down_sample_batch
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        actor = object.__new__(FSDPActor)
        for selection in (False, True):
            actor.distillation_plan = DistillationPlan(
                enabled=True, need_rollout_topk=selection
            )
            for empty_ranks in ((0,), (1,), (0, 1)):
                result = RolloutResult(
                    num_sequence=2,
                    group_size=2,
                    prompt_lengths=[1, 1],
                    prompt_ids=[[1], [1]],
                    response_lengths=[1, 1],
                    response_ids=[[2], [2]],
                    is_end=[True, True],
                    rewards=[0.0, 0.0] if rank in empty_ranks else [0.0, 1.0],
                    response_texts=["answer", "answer"],
                    teacher_requests=[
                        TeacherScoreRequest(
                            str(i),
                            str(i),
                            "g",
                            "default",
                            (1, 2),
                            (False, True),
                            1,
                            "tok",
                            student_policy_version="0",
                        )
                        for i in range(2)
                    ],
                )
                result = down_sample_batch(result, {"reject_equal_reward": True})
                assert result.num_sequence == 2
                with (
                    patch.object(Worker, "torch_device_type", "cpu"),
                    patch.object(torch.Tensor, "cuda", lambda tensor: tensor),
                ):
                    batch = RolloutResult.merge_batches(
                        [result.to_actor_batch(1, 2, 0)]
                    )
                    assert actor.prepare_distillation_targets(batch) is None
                # No rank may have started selection or consumed the Teacher schema.
                assert "teacher_requests" in batch
        actor.distillation_plan = DistillationPlan(enabled=True, need_rollout_topk=True)
        with patch.object(Worker, "torch_device_type", "cpu"):
            batch = {
                "input_ids": torch.ones(2, 2, dtype=torch.long),
                "response_lengths": torch.tensor([0, 0] if rank == 0 else [1, 1]),
            }
            assert actor.prepare_distillation_targets(batch) is None
            batch["response_lengths"].fill_(1)
            assert actor.prepare_distillation_targets(batch) is batch
    finally:
        dist.destroy_process_group()


class TestDistillation(unittest.TestCase):
    def test_mixed_teacher_gradients_use_global_denominator(self):
        from rlinf.data.schema.distillation import (
            SampleContext,
            TeacherTargets,
            teacher_targets_to_batch,
        )

        keys = ("code", "math", "math")
        mask = torch.tensor(
            [[False, True, False], [False, True, True], [False, True, True]]
        )
        targets = [
            TeacherTargets(
                str(i),
                key,
                key + "-model",
                "sampled",
                None,
                torch.ones(3, 1, dtype=torch.long),
                torch.full((3, 1), -0.8 if key == "code" else -1.5),
                mask[i],
                SampleContext(str(i), str(i), key, int(key == "math")),
            )
            for i, key in enumerate(keys)
        ]
        batch = teacher_targets_to_batch(
            targets, [1] * 3, [2] * 3, 3, response_only=False
        )
        batch["response_mask"] = mask
        current = (
            torch.tensor([0.3, 0.8, -0.2]).expand(3, 3, 3).clone().requires_grad_()
        )
        teacher_logits = torch.tensor(
            [[0.2, 0.7, 0.1], [0.7, 0.1, 0.2], [0.7, 0.1, 0.2]]
        )
        teacher_logprobs = teacher_logits.log().unsqueeze(1).expand_as(current)
        sampled = current.log_softmax(-1)[..., 1]
        batch["rollout_logprobs"] = sampled.detach()
        for mode in ("k1", "k2", "k3", "abs", *MODES):
            for pg in (
                (True,)
                if mode == "k1"
                else (False,)
                if mode in MODES
                else (False, True)
            ):
                for topk in (2, -1) if mode in MODES else (1,):
                    with self.subTest(mode=mode, pg=pg, topk=topk):
                        cfg = DistillationLossConfig(
                            loss_mode=mode,
                            use_policy_gradient=pg,
                            topk=topk,
                            topk_source="student"
                            if mode.startswith("reverse")
                            else "teacher",
                        )
                        plan = DistillationPlan(
                            enabled=True,
                            teacher_keys=("code", "math"),
                            use_policy_gradient=pg,
                            target_format="full"
                            if topk == -1
                            else "sparse"
                            if mode in MODES
                            else "sampled",
                        )
                        reduction = DistillationReductionContext(5)

                        def loss_for(rows):
                            forward = DistillationForwardOutput(logprobs=sampled[rows])
                            if mode in MODES:
                                scores = teacher_logprobs[rows]
                                ids = None
                                if topk > 0:
                                    source = (
                                        current[rows]
                                        if cfg.topk_source == "student"
                                        else scores
                                    )
                                    ids = source.topk(topk, dim=-1).indices
                                    scores = scores.gather(-1, ids)
                                distribution = compute_distribution_loss(
                                    current[rows],
                                    ids,
                                    scores,
                                    cfg,
                                    valid_mask=mask[rows],
                                )
                                forward.distribution_losses = (
                                    distribution.distribution_losses
                                )
                                forward.teacher_mass = distribution.teacher_mass
                            return compute_distillation_loss(
                                forward,
                                {k: v[rows] for k, v in batch.items()},
                                plan=plan,
                                config=cfg,
                                reduction=reduction,
                            )

                        mixed, metrics = loss_for(slice(None))
                        self.assertEqual(
                            metrics["distillation/math/valid_tokens"].item(), 4
                        )
                        blocks = loss_for(slice(0, 1))[0] + loss_for(slice(1, None))[0]
                        torch.testing.assert_close(mixed, blocks)
                        torch.testing.assert_close(
                            torch.autograd.grad(mixed, current, retain_graph=True)[0],
                            torch.autograd.grad(blocks, current, retain_graph=True)[0],
                        )

    def test_mc_k_actor_loss_and_gradients_use_each_behavior_sample(self):
        from types import SimpleNamespace

        from rlinf.workers.actor.distillation import fsdp_distillation_forward

        config = DistillationLossConfig(loss_mode="k1", mc_k=3)
        tokens = torch.tensor([[0, 1, 2, 1]])
        ids = torch.tensor([[[0, 0, 0], [1, 1, 0], [2, 1, 2], [1, 2, 2]]])
        mask = torch.tensor([[False, True, False, True]])
        teacher = torch.tensor(
            [[[-1.0] * 3, [-0.7, -0.7, -1.5], [-1.0] * 3, [-0.1, -3.0, -3.0]]]
        )
        behavior = torch.tensor(
            [[[-1.0] * 3, [-1.1, -1.1, -0.8], [-1.0] * 3, [-2.0, -0.5, -0.5]]]
        )
        batch = {
            "input_ids": tokens,
            "response_mask": mask,
            "teacher_valid_mask": mask,
            "teacher_logprobs": teacher,
            "teacher_token_ids": ids,
            "distillation_behavior_logprobs": behavior,
        }
        for separate in (False, True):
            plan = DistillationPlan(
                enabled=True,
                separate_async=separate,
                canonical_loss_mode="k1",
                target_format="mc",
                use_policy_gradient=True,
                need_task_rewards=False,
                mc_k=3,
            )
            actor = SimpleNamespace(
                distillation_plan=plan,
                distillation_loss_config=config,
                compute_logprobs=lambda z, label: (
                    z.log_softmax(-1).gather(-1, label[:, None]).squeeze(-1)
                ),
            )
            z = torch.tensor(
                [[[0.1, 0.3, 0.5], [0.2, 0.1, 0.5], [0.6, -0.1, 0.5], [0.0, 0.0, 0.0]]],
                requires_grad=True,
            )
            output = fsdp_distillation_forward(
                actor, z, batch, packed=False, starts=[0], ends=[4], response_only=False
            )
            loss, metrics = compute_distillation_loss(
                output,
                batch,
                plan=plan,
                config=config,
                reduction=DistillationReductionContext(2),
            )
            current = z[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:])
            advantage = (teacher[:, 1:] - current).detach()
            ratio = (current - behavior[:, 1:]).exp()
            expected = -torch.minimum(
                ratio * advantage, ratio.clamp(0.8, 1.28) * advantage
            )
            expected = expected[mask[:, 1:]].mean()
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(
                torch.autograd.grad(loss, z)[0], torch.autograd.grad(expected, z)[0]
            )
            self.assertEqual(metrics["distillation/token_count"].item(), 2)

    def test_async_mc4_batch_pack_preserves_behavior_and_gradients(self):
        from types import SimpleNamespace

        from rlinf.data.schema.distillation import TeacherScoreRequest, TeacherTargets
        from rlinf.data.schema.reasoning_results import DynamicRolloutResult
        from rlinf.workers.actor.distillation import fsdp_distillation_forward

        sequences = [[0, 1, 2], [0, 1, 2, 3, 4]]
        prompts = [1, 3]
        generator = torch.Generator().manual_seed(23)
        targets = []
        for i, (sequence, prompt_length) in enumerate(zip(sequences, prompts)):
            n = len(sequence)
            ids = torch.randint(0, 5, (n, 4), generator=generator)
            ids[:, 0] = torch.tensor(sequence)
            mask = torch.arange(n) >= prompt_length
            request = TeacherScoreRequest(
                str(i),
                "sample",
                "group",
                "default",
                tuple(sequence),
                tuple(mask.tolist()),
                None,
                "vocab",
                selected_token_ids=tuple(map(tuple, ids.tolist())),
                mc_k=4,
            )
            target = TeacherTargets(
                request.request_id,
                "default",
                "model",
                request.target_format,
                None,
                ids,
                -torch.rand(n, 4, generator=generator) - 0.3,
                mask,
                behavior_logprobs=-torch.rand(n, 4, generator=generator) - 0.2,
            )
            target.validate(request, 5)
            targets.append(target)
        result = DynamicRolloutResult(
            num_sequence=2,
            group_size=1,
            idx_to_traj=[0, 0],
            input_ids=sequences,
            prompt_lengths=prompts,
            response_lengths=[2, 2],
            is_end=[False, True],
            teacher_targets=targets,
        )
        original = result.to_actor_batch()
        packed = result.pack_traj_batch({}, original)
        self.assertEqual(len(packed["input_ids"]), 1)
        torch.testing.assert_close(
            packed["distillation_behavior_logprobs"][0][1:],
            torch.cat([t.behavior_logprobs[t.valid_mask] for t in targets]),
        )
        config = DistillationLossConfig(loss_mode="k1", mc_k=4)
        plan = DistillationPlan(
            enabled=True,
            separate_async=True,
            target_format="mc",
            canonical_loss_mode="k1",
            mc_k=4,
            use_policy_gradient=True,
            need_current_logprobs=False,
            need_task_rewards=False,
        )
        actor = SimpleNamespace(distillation_plan=plan, distillation_loss_config=config)
        weight = torch.nn.Parameter(torch.randn(5, 5, generator=generator))

        def loss(batch):
            dense = result.materialize_actor_batch(batch, 6, 0)
            logits = weight[dense["input_ids"]]
            output = fsdp_distillation_forward(
                actor,
                logits,
                dense,
                packed=False,
                starts=[0] * len(logits),
                ends=[len(ids) for ids in batch["input_ids"]],
                response_only=False,
            )
            self.assertTrue(
                (output.distribution_losses[~dense["teacher_valid_mask"]] == 0).all()
            )
            return compute_distillation_loss(
                output,
                dense,
                plan=plan,
                config=config,
                reduction=DistillationReductionContext(4),
            )[0]

        expected, actual = loss(original), loss(packed)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, weight)[0],
            torch.autograd.grad(expected, weight)[0],
        )

    def test_separate_async_derives_behavior_and_support(self):
        cfg = {
            "runner": {"execution_mode": "separate_async"},
            "algorithm": {"sampling_params": {"temperature": 1.0}},
            "distillation": {
                "enabled": True,
                "teacher_models": {"x": {"model_path": "teacher"}},
            },
        }
        cfg["distillation"]["distillation_loss"] = loss = {"loss_mode": "k1", "mc_k": 4}
        plan = build_distillation_plan(cfg)
        self.assertTrue(plan.separate_async and plan.need_old_logprobs)
        self.assertEqual((plan.target_format, plan.mc_k), ("mc", 4))
        cfg["algorithm"]["recompute_logprobs"] = True
        with self.assertRaisesRegex(ValueError, "behavior"):
            build_distillation_plan(cfg)
        del cfg["algorithm"]["recompute_logprobs"]
        loss.update(
            loss_mode="reverse_kl_topk",
            mc_k=1,
            topk_source="student",
            use_policy_gradient=False,
        )
        with self.assertRaisesRegex(ValueError, "Student top-k"):
            build_distillation_plan(cfg)
        cfg["runner"]["execution_mode"] = "sync"
        self.assertTrue(build_distillation_plan(cfg).need_rollout_topk)
        cfg["runner"]["async_mode"] = True
        with self.assertRaisesRegex(ValueError, "disagrees"):
            build_distillation_plan(cfg)

    def test_distillation_rejects_session_server_on_both_execution_modes(self):
        cfg = {
            "algorithm": {"sampling_params": {"temperature": 1.0}},
            "distillation": {
                "enabled": True,
                "teacher_models": {"default": {"model_path": "teacher"}},
            },
        }
        for mode in ("sync", "separate_async"):
            cfg["runner"] = {"execution_mode": mode}
            self.assertTrue(build_distillation_plan(cfg).enabled)
            cfg["session_server"] = {"enable": False}
            self.assertTrue(build_distillation_plan(cfg).enabled)
            cfg["session_server"]["enable"] = True
            with self.assertRaisesRegex(ValueError, "session_server.enable=False"):
                build_distillation_plan(cfg)
            del cfg["session_server"]

    def test_policy_gradient_rejects_greedy_sampling(self):
        cfg = {
            "distillation": {
                "enabled": True,
                "teacher_models": {"default": {"model_path": "teacher"}},
            },
            "algorithm": {
                "sampling_params": {
                    "do_sample": False,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                }
            },
        }
        with self.assertRaisesRegex(ValueError, "do_sample=True"):
            build_distillation_plan(cfg)
        cfg["algorithm"]["sampling_params"]["do_sample"] = True
        self.assertTrue(build_distillation_plan(cfg).use_policy_gradient)
        cfg["algorithm"]["sampling_params"]["do_sample"] = False
        cfg["distillation"]["distillation_loss"] = {"use_policy_gradient": False}
        self.assertFalse(build_distillation_plan(cfg).use_policy_gradient)

    def test_policy_gradient_validates_effective_sglang_sampling(self):
        import copy

        sampling = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": -1}
        cfg = {
            "distillation": {
                "enabled": True,
                "teacher_models": {"default": {"model_path": "teacher"}},
            },
            "algorithm": {"sampling_params": sampling},
            "rollout": {"rollout_backend": "sglang"},
        }
        for override in (
            {"do_sample": False},
            {"temperature": 0.7},
            {"top_p": 0.9},
            {"top_k": 10},
            {"repetition_penalty": 1.1},
            {"min_p": 0.1},
            {"min_new_tokens": 2},
            {"presence_penalty": 0.1},
            {"logit_bias": {"3": 1}},
        ):
            with self.subTest(override=override):
                cfg["rollout"]["sampling_params"] = {**sampling, **override}
                before = copy.deepcopy(cfg)
                with self.assertRaisesRegex(ValueError, "Distillation PG"):
                    build_distillation_plan(cfg)
                self.assertEqual(cfg, before)
                cfg["rollout"]["rollout_backend"] = "vllm"
                self.assertTrue(build_distillation_plan(cfg).use_policy_gradient)
                cfg["rollout"]["rollout_backend"] = "sglang"
        cfg["rollout"]["sampling_params"] = None
        self.assertTrue(build_distillation_plan(cfg).use_policy_gradient)
        cfg["algorithm"]["sampling_params"] = {**sampling, "do_sample": False}
        with self.assertRaises(ValueError):
            build_distillation_plan(cfg)
        cfg["rollout"]["sampling_params"] = sampling
        self.assertTrue(build_distillation_plan(cfg).use_policy_gradient)

        for actor_sampling in ({"temperature": 0.5}, {}, None):
            with self.subTest(actor_sampling=actor_sampling):
                cfg["algorithm"]["sampling_params"] = actor_sampling
                with self.assertRaisesRegex(
                    ValueError, r"algorithm\.sampling_params\.temperature"
                ):
                    build_distillation_plan(cfg)

    def test_async_joint_reward_grpo_uses_reasoning_preset(self):
        from contextlib import nullcontext
        from pathlib import Path
        from types import SimpleNamespace

        from omegaconf import OmegaConf

        from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

        root = Path(__file__).resolve().parents[2]
        cfg = OmegaConf.load(
            root
            / "examples/reasoning/config/math/qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang.yaml"
        )
        cfg.distillation.distillation_loss.use_task_rewards = True
        cfg.algorithm.group_size = 2
        actor = MAFSDPActor.__new__(MAFSDPActor)
        actor.cfg = cfg
        actor.distillation_plan = build_distillation_plan(cfg)
        actor.task_type = cfg.runner.task_type
        actor.reinpp_kl_beta = 0.0
        actor.kl_penalty_type = cfg.algorithm.kl_penalty_type
        actor.worker_timer = nullcontext
        actor.torch_platform = SimpleNamespace(
            current_device=lambda: torch.device("cpu")
        )
        batch = {
            "response_mask": [
                torch.ones(3, dtype=torch.bool),
                torch.ones(3, dtype=torch.bool),
            ],
            "rollout_logprobs": [torch.zeros(3), torch.zeros(3)],
            "rewards": torch.tensor([0.0, 1.0]),
            "input_ids": [
                torch.ones(3, dtype=torch.long),
                torch.ones(3, dtype=torch.long),
            ],
            "idx_to_traj": [0, 1],
        }
        advantages = actor.compute_advantages_and_returns(batch)["advantages"]
        self.assertTrue((advantages[0] < 0).all())
        torch.testing.assert_close(advantages[0], -advantages[1])

    def test_megatron_distribution_uses_model_vocabulary(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from omegaconf import OmegaConf

        topology = SimpleNamespace(
            get_data_parallel_world_size=lambda: 1,
            get_tensor_model_parallel_rank=lambda: 0,
            get_tensor_model_parallel_group=lambda: dist.group.WORLD,
        )
        with patch.dict(
            sys.modules, {"megatron.core": SimpleNamespace(parallel_state=topology)}
        ):
            from rlinf.workers.actor.megatron_distillation import distribution_processor

        config = DistillationLossConfig(
            loss_mode="forward_kl_topk_tail", topk=2, use_policy_gradient=False
        )
        actor = SimpleNamespace(
            tokenizer=range(5),
            cfg=OmegaConf.create({"actor": {"model": {"padded_vocab_size": 8}}}),
            distillation_loss_config=config,
            _distillation_head_size=8,
            _distillation_vocab_size=5,
        )
        logits = torch.arange(16.0).reshape(1, 2, 8).requires_grad_()
        ids = torch.tensor([[[4, 3], [2, 0]]])
        teacher = torch.zeros_like(logits).log_softmax(-1).gather(-1, ids)
        mask = torch.ones(1, 2, dtype=torch.bool)
        expected = compute_distribution_loss(logits, ids, teacher, config)
        with tempfile.TemporaryDirectory() as directory:
            dist.init_process_group(
                "gloo", init_method=f"file://{directory}/init", rank=0, world_size=1
            )
            try:
                actual = distribution_processor(actor, logits, teacher, mask, ids)
                torch.testing.assert_close(
                    actual["distribution_losses"], expected.distribution_losses
                )
                torch.testing.assert_close(
                    torch.autograd.grad(
                        actual["distribution_losses"].sum(), logits, retain_graph=True
                    )[0],
                    torch.autograd.grad(expected.distribution_losses.sum(), logits)[0],
                )
            finally:
                dist.destroy_process_group()

    def test_megatron_joint_loss_preserves_token_weighting(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from omegaconf import OmegaConf

        # Only the external Megatron topology API is needed for this CPU test.
        topology = SimpleNamespace(get_data_parallel_world_size=lambda: 1)
        with patch.dict(
            sys.modules, {"megatron.core": SimpleNamespace(parallel_state=topology)}
        ):
            from rlinf.workers.actor.megatron_distillation import (
                combine_actor_distillation,
            )

        actor = SimpleNamespace(
            response_len=3,
            distillation_plan=DistillationPlan(
                enabled=True,
                canonical_loss_mode="forward_kl_topk",
                target_format="sparse",
                need_task_rewards=True,
            ),
            distillation_loss_config=DistillationLossConfig(
                loss_mode="forward_kl_topk",
                use_policy_gradient=False,
                use_task_rewards=True,
                distillation_loss_coef=0.7,
            ),
            cfg=OmegaConf.create(
                {
                    "algorithm": {
                        "loss_agg_func": "token-mean",
                        "use_valid_token_scale": True,
                    }
                }
            ),
            global_valid_token=4,
            num_microbatches=2,
            _distillation_denominator=3,
        )
        current = torch.zeros(2, 3, requires_grad=True)
        distributions = torch.tensor(
            [[2.0, 0.0, 0.0], [2.0, 4.0, 6.0]], requires_grad=True
        )
        masks = torch.tensor([[True, False, False], [True, True, True]])
        teacher_masks = torch.tensor([[True, False, False], [False, True, True]])
        advantages = torch.tensor([[1.0, 0.0, 0.0], [3.0, 3.0, 3.0]])
        entropy = torch.tensor([[1.0, 0.0, 0.0], [3.0, 3.0, 3.0]], requires_grad=True)
        ref_kl = torch.tensor([[4.0, 0.0, 0.0], [2.0, 2.0, 2.0]], requires_grad=True)
        combined = []
        for i in range(2):
            task_loss, _ = compute_ppo_actor_loss(
                current[i : i + 1],
                torch.zeros(1, 3),
                0.2,
                0.2,
                advantages[i : i + 1],
                loss_mask=masks[i : i + 1],
            )
            output = {
                "distribution_losses": torch.nn.functional.pad(
                    distributions[i : i + 1], (0, 1)
                )
            }
            batch = {
                "response_mask": torch.nn.functional.pad(masks[i : i + 1], (1, 0)),
                "teacher_valid_mask": teacher_masks[i : i + 1],
                "teacher_logprobs": torch.zeros(1, 3, 1),
            }
            loss, _ = combine_actor_distillation(
                actor,
                output,
                batch,
                task_loss,
                dynamic=False,
                regularization_loss=-0.2 * entropy[i : i + 1][masks[i : i + 1]].mean()
                + 0.3 * ref_kl[i : i + 1][masks[i : i + 1]].mean(),
            )
            combined.append(loss)
        actual = torch.stack(combined).mean()
        expected = -(current.exp() * advantages)[masks].sum() / 4
        expected = expected + 0.7 * distributions[teacher_masks].sum() / 3
        expected = expected - 0.2 * entropy[masks].mean() + 0.3 * ref_kl[masks].mean()
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(
            actual, (current, distributions, entropy, ref_kl), retain_graph=True
        )
        expected_grad = torch.autograd.grad(
            expected, (current, distributions, entropy, ref_kl)
        )
        for actual_value, expected_value in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual_value, expected_value)

    def test_fsdp_sampled_logprobs_keep_model_vocabulary(self):
        from rlinf.workers.actor.distillation import fsdp_distillation_forward
        from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

        actor = object.__new__(FSDPActor)
        actor.distillation_plan = DistillationPlan(need_entropy=True)
        actor.distillation_loss_config = DistillationLossConfig()
        actor.tokenizer = range(5)
        actor.response_len = 2
        actor.entropy_op_type = "torch"
        for packed in (False, True):
            for response_only in (False, True):
                with self.subTest(packed=packed, response_only=response_only):
                    z = torch.zeros(1, 3, 8, requires_grad=True)
                    batch = {
                        "input_ids": torch.tensor([[1, 2, 3]]),
                        "response_mask": torch.tensor([[False, True, True]]),
                        "teacher_valid_mask": torch.ones(
                            1, 2 if response_only else 3, dtype=torch.bool
                        ),
                    }
                    out = fsdp_distillation_forward(
                        actor,
                        z,
                        batch,
                        packed=packed,
                        starts=[0],
                        ends=[3],
                        response_only=response_only,
                    )
                    expected = actor.compute_logprobs(
                        z[:, :2], batch["input_ids"][:, 1:]
                    )
                    actual = out.logprobs[:, -2:]
                    torch.testing.assert_close(
                        (actual - expected).exp(), torch.ones_like(actual)
                    )
                    torch.testing.assert_close(
                        out.entropy[:, -2:],
                        torch.full_like(actual, torch.tensor(8.0).log()),
                    )
                    torch.testing.assert_close(
                        torch.autograd.grad(actual.sum(), z, retain_graph=True)[0],
                        torch.autograd.grad(expected.sum(), z)[0],
                    )

    def test_fsdp_distribution_uses_complete_model_vocabulary(self):
        from rlinf.workers.actor.distillation import fsdp_distillation_forward
        from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

        actor = object.__new__(FSDPActor)
        actor.distillation_plan = DistillationPlan(
            canonical_loss_mode="forward_kl_topk", target_format="sparse"
        )
        actor.distillation_loss_config = DistillationLossConfig(
            loss_mode="forward_kl_topk", topk=2, use_policy_gradient=False
        )
        actor._distillation_vocab_size = 5
        actor.tokenizer = range(5)
        actor.response_len = 1
        actor.entropy_op_type = "torch"
        z = torch.zeros(1, 2, 8)
        z[..., 5:] = 10
        batch = {
            "input_ids": torch.tensor([[1, 2]]),
            "response_mask": torch.tensor([[False, True]]),
            "teacher_valid_mask": torch.tensor([[True]]),
            "teacher_token_ids": torch.tensor([[[4, 3]]]),
            "teacher_logprobs": z[:, :1].log_softmax(-1)[..., [4, 3]],
        }
        kwargs = {"packed": False, "starts": [0], "ends": [2], "response_only": True}
        out = fsdp_distillation_forward(actor, z, batch, **kwargs)
        torch.testing.assert_close(out.distribution_losses, torch.zeros(1, 1))
        expected_mass = z[:, :1].softmax(-1)[..., [4, 3]].sum(-1)
        torch.testing.assert_close(out.student_mass, expected_mass)
        torch.testing.assert_close(out.teacher_mass, expected_mass)
        torch.testing.assert_close(
            out.logprobs, actor.compute_logprobs(z[:, :1], batch["input_ids"][:, 1:])
        )

    def test_config_aliases_and_invalid_combinations(self):
        for alias, canonical in [("kl", "k1"), ("mse", "k2"), ("low_var_kl", "k3")]:
            self.assertEqual(
                DistillationLossConfig(loss_mode=alias).canonical_loss_mode, canonical
            )
        for mode in ("kl", "k1"):
            with self.assertRaises(ValueError):
                DistillationLossConfig(loss_mode=mode, use_policy_gradient=False)
        for k in (0, -2, True):
            with self.assertRaisesRegex(ValueError, "positive topk"):
                DistillationLossConfig(
                    loss_mode="forward_kl_topk", topk=k, use_policy_gradient=False
                )
        for mode in MODES:
            with self.assertRaisesRegex(ValueError, "use_policy_gradient=False"):
                DistillationLossConfig(loss_mode=mode, use_policy_gradient=True)
        for mode in ("reverse_kl_topk", "reverse_kl_topk_tail"):
            with self.assertRaises(ValueError):
                DistillationLossConfig(
                    loss_mode=mode, topk_source="teacher", use_policy_gradient=False
                )
            DistillationLossConfig(loss_mode=mode, topk=-1, use_policy_gradient=False)
        with self.assertRaises(ValueError):
            DistillationLossConfig(
                loss_mode="reverse_kl_topk_tail",
                topk_source="student",
                log_prob_min_clamp=-10,
                use_policy_gradient=False,
            )

    def test_plan_dependencies_and_no_config_mutation(self):
        import copy

        cfg = {
            "distillation": {
                "enabled": True,
                "teacher_models": {"default": {"model_path": "teacher"}},
                "distillation_loss": {
                    "loss_mode": "reverse_kl_topk_tail",
                    "topk_source": "student",
                    "use_policy_gradient": False,
                },
            }
        }
        before = copy.deepcopy(cfg)
        plan = build_distillation_plan(cfg)
        self.assertFalse(
            plan.need_old_logprobs
            or plan.need_task_advantages
            or plan.need_current_logprobs
        )
        self.assertTrue(plan.need_rollout_topk)
        self.assertEqual(cfg, before)

    def test_sampled_estimators_and_gradients(self):
        for mode in ("k1", "k2", "abs", "k3", "kl", "mse", "low_var_kl"):
            with self.subTest(mode=mode):
                s = torch.tensor([-0.2, -2.0, -25.0], requires_grad=True)
                t = torch.tensor([-1.0, -1.0, -0.1], requires_grad=True)
                config = DistillationLossConfig(loss_mode=mode)
                result = compute_distillation_tokens(s, t, config=config)
                d = s - t.detach()
                canonical = config.canonical_loss_mode
                expected = {
                    "k1": lambda: d,
                    "k2": lambda: d.square() / 2,
                    "abs": lambda: d.abs(),
                    "k3": lambda: (
                        (-d).clamp(-20, 20).exp() - (-d).clamp(-20, 20) - 1
                    ).clamp(-10, 10),
                }[canonical]()
                torch.testing.assert_close(result, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(result.sum(), s)[0],
                    torch.autograd.grad(expected.sum(), s)[0],
                )
                self.assertIsNone(t.grad)

    def test_distribution_values_and_gradients(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for mode in MODES:
                for k in (3, 7, -1):
                    with self.subTest(device=device, mode=mode, k=k):
                        torch.manual_seed(7)
                        z = torch.randn(2, 4, 7, device=device, requires_grad=True)
                        teacher = torch.randn_like(z, requires_grad=True)
                        ids = (
                            z.detach().argsort(-1, descending=True)[..., :k]
                            if k > 0
                            else None
                        )
                        scores = teacher.log_softmax(-1)
                        if ids is not None:
                            scores = scores.gather(-1, ids)
                        config = DistillationLossConfig(
                            loss_mode=mode,
                            topk=k,
                            topk_source="student",
                            use_policy_gradient=False,
                        )
                        actual = compute_distribution_loss(
                            z, ids, scores, config
                        ).distribution_losses
                        expected = reference(z, teacher, ids, mode)
                        torch.testing.assert_close(
                            actual, expected, atol=2e-6, rtol=2e-5
                        )
                        actual_grad, teacher_grad = torch.autograd.grad(
                            actual.sum(),
                            (z, teacher),
                            retain_graph=True,
                            allow_unused=True,
                        )
                        self.assertIsNone(teacher_grad)
                        expected_grad = torch.autograd.grad(expected.sum(), z)[0]
                        torch.testing.assert_close(
                            actual_grad, expected_grad, atol=2e-6, rtol=2e-5
                        )
                        self.assertGreater(actual_grad.abs().sum().item(), 0)
                        self.assertIsNone(teacher.grad)

    def test_masked_nan_and_zero_microbatch(self):
        for mode in MODES:
            z = torch.full((2, 3, 7), float("nan"), requires_grad=True)
            ids = torch.full((2, 3, 3), -99, dtype=torch.long)
            teacher = torch.full((2, 3, 3), float("nan"))
            config = DistillationLossConfig(
                loss_mode=mode, topk=3, topk_source="student", use_policy_gradient=False
            )
            loss = compute_distribution_loss(
                z, ids, teacher, config, valid_mask=torch.zeros(2, 3, dtype=torch.bool)
            ).distribution_losses.sum()
            loss.backward()
            self.assertEqual(loss.item(), 0)
            torch.testing.assert_close(z.grad, torch.zeros_like(z))

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            compute_distribution_loss(
                torch.zeros(1, 5),
                torch.tensor([[1, 1]]),
                torch.full((1, 2), -2.0),
                DistillationLossConfig(
                    loss_mode="forward_kl_topk", topk=2, use_policy_gradient=False
                ),
            )

    def test_reverse_tail_teacher_zero_mass(self):
        z = torch.tensor([[0.3, -0.7, -1.2]], requires_grad=True)
        teacher = torch.tensor([[0.0]])
        config = DistillationLossConfig(
            loss_mode="reverse_kl_topk_tail",
            topk=1,
            topk_source="student",
            use_policy_gradient=False,
        )
        output = compute_distribution_loss(z, torch.tensor([[0]]), teacher, config)
        self.assertGreater(output.tail_loss.item(), 0)
        output.distribution_losses.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_pg_clipping_order_and_old_policy_detached(self):
        s = torch.tensor([[0.0, 2.0, -2.0, 30.0]], requires_grad=True)
        old = torch.zeros_like(s, requires_grad=True)
        d = torch.tensor([[1.0, -2.0, 2.0, 0.5]], requires_grad=True)
        weights = torch.tensor([[0.1, 2.0, 3.0, 0.4]])
        cfg = DistillationLossConfig(loss_mode="k1")
        actual, _ = compute_distillation_pg_tokens(
            s, old, d, config=cfg, rollout_is_weights=weights
        )
        ratio = s.clamp(-20, 20).exp()
        advantage = -d.detach()
        base = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(0.8, 1.28))
        expected = (
            torch.where(advantage < 0, torch.minimum(base, -advantage * 3), base)
            * weights
        )
        torch.testing.assert_close(actual, expected)
        expected_grad = torch.autograd.grad(expected.sum(), s, retain_graph=True)[0]
        actual.sum().backward()
        torch.testing.assert_close(s.grad, expected_grad)
        self.assertIsNone(old.grad)
        self.assertIsNone(d.grad)

    def test_original_ppo_reduction_uses_same_token_contract(self):
        s = torch.tensor([[0.0, 0.8, -1.0]], requires_grad=True)
        old = torch.zeros_like(s)
        advantage = torch.tensor([[1.0, -2.0, 0.3]])
        mask = torch.tensor([[True, True, False]])
        tokens, _ = compute_ppo_actor_loss_tokens(
            s,
            old,
            advantage,
            mask,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            clip_ratio_c=3,
        )
        loss, _ = compute_ppo_actor_loss(
            s, old, 0.2, 0.2, advantage, loss_mask=mask, clip_ratio_c=3
        )
        torch.testing.assert_close(loss, tokens[mask].mean())

    def test_global_reduction_invariant_to_microbatch_and_dp_partition(self):
        mask = torch.tensor(
            [[True, True, False], [True, False, False], [True, True, True]]
        )
        x = torch.arange(9.0).reshape(3, 3).requires_grad_()
        expected = x.square()[mask].mean()
        context = DistillationReductionContext(
            mask.sum().item(), dp_size=2, gradient_divisor=3
        )
        actual = (
            sum(
                context.reduce(x[i : i + 1].square(), mask[i : i + 1]) / 3
                for i in range(3)
            )
            / 2
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0]
        )
        self.assertEqual(
            combine_distillation_and_task_loss(
                None, x.sum(), use_task_rewards=False, coefficient=10
            ).item(),
            x.sum().item(),
        )

    def test_sequence_reductions_and_empty_update(self):
        mask = torch.tensor(
            [[True, True, False], [True, False, False], [False, False, False]]
        )
        x = torch.arange(9.0).reshape(3, 3).requires_grad_()
        for mode in ("seq-mean-token-mean", "seq-mean-token-sum"):
            context = DistillationReductionContext(2, mode=mode)
            actual = sum(
                context.reduce(x[i : i + 1], mask[i : i + 1]) for i in range(3)
            )
            expected = (
                (x[0, :2].mean() + x[1, 0]) / 2
                if mode.endswith("token-mean")
                else (x[0, :2].sum() + x[1, 0]) / 2
            )
            torch.testing.assert_close(actual, expected)
        zero = DistillationReductionContext(0).reduce(
            x.square(), torch.zeros_like(mask)
        )
        zero.backward()
        self.assertEqual(zero.item(), 0)
        torch.testing.assert_close(x.grad, torch.zeros_like(x))

    def test_distillation_metrics_support_microbatch_aggregation(self):
        response_mask = torch.tensor([[True, True, False], [True, True, True]])
        teacher_valid_mask = torch.tensor([[True, False, True], [True, True, False]])
        for mode in ("k1", "forward_kl_topk"):
            with self.subTest(mode=mode):
                config = DistillationLossConfig(
                    loss_mode=mode, use_policy_gradient=mode == "k1"
                )
                plan = build_distillation_plan(
                    {
                        "algorithm": {"sampling_params": {"temperature": 1.0}},
                        "distillation": {
                            "enabled": True,
                            "teacher_models": {"default": {"model_path": "teacher"}},
                            "distillation_loss": {
                                "loss_mode": mode,
                                "use_policy_gradient": config.use_policy_gradient,
                            },
                        },
                    }
                )
                microbatch_metrics = []
                for i in range(2):
                    _, metrics = compute_distillation_loss(
                        DistillationForwardOutput(
                            logprobs=torch.full((1, 3), -1.0, requires_grad=True),
                            distribution_losses=torch.ones(1, 3, requires_grad=True),
                        ),
                        {
                            "response_mask": response_mask[i : i + 1],
                            "teacher_valid_mask": teacher_valid_mask[i : i + 1],
                            "teacher_logprobs": torch.full((1, 3, 1), -1.2),
                            "rollout_logprobs": torch.full((1, 3), -1.0),
                        },
                        plan=plan,
                        config=config,
                        reduction=DistillationReductionContext(
                            3, dp_size=1, gradient_divisor=2
                        ),
                    )
                    microbatch_metrics.append(metrics)
                means = {
                    key: torch.stack([m[key] for m in microbatch_metrics]).mean()
                    for key in microbatch_metrics[0]
                }
                self.assertEqual(means["distillation/token_count"].item(), 3.0)
                self.assertTrue(all(torch.isfinite(value) for value in means.values()))

    def test_pure_distillation_metrics_without_task_fields(self):
        from rlinf.utils.distributed import (
            compute_rollout_metrics,
            compute_rollout_metrics_dynamic,
        )

        batch = {
            "input_ids": torch.ones(2, 5, dtype=torch.long),
            "prompt_lengths": torch.tensor([1, 2]),
            "response_lengths": torch.tensor([3, 2]),
        }
        dynamic_batch = {
            "input_ids": [
                torch.ones(4, dtype=torch.long),
                torch.ones(4, dtype=torch.long),
                torch.ones(4, dtype=torch.long),
            ],
            "prompt_lengths": torch.tensor([1, 2, 1]),
            "response_lengths": torch.tensor([3, 2, 1]),
            "rewards": torch.tensor([1.0, 1.0, 0.0]),
            "idx_to_traj": [0, 0, 1],
        }
        with tempfile.TemporaryDirectory() as directory:
            dist.init_process_group(
                "gloo", init_method=f"file://{directory}/init", rank=0, world_size=1
            )
            try:
                for function in (
                    compute_rollout_metrics,
                    compute_rollout_metrics_dynamic,
                ):
                    metrics, prompts, responses = function(batch, 2, 3)
                    self.assertIsInstance(metrics["prompt_length"], float)
                    self.assertIsInstance(metrics["response_length"], float)
                    self.assertEqual(metrics["prompt_length"], 1.5)
                    self.assertEqual(metrics["response_length"], 2.5)
                    self.assertNotIn("reward_scores", metrics)
                    self.assertEqual(prompts.device.type, "cpu")
                    self.assertEqual(prompts.tolist(), [1, 2])
                    self.assertEqual(responses.tolist(), [3, 2])
                dyn_metrics, _, _ = compute_rollout_metrics_dynamic(dynamic_batch, 2, 3)
                self.assertIsInstance(dyn_metrics["reward_scores_traj"], float)
                self.assertAlmostEqual(dyn_metrics["reward_scores_traj"], 0.5)
                self.assertAlmostEqual(dyn_metrics["reward_scores"], 2.0 / 3.0)
            finally:
                dist.destroy_process_group()

    def test_vocab_parallel_rejects_out_of_range_and_duplicate_teacher_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            dist.init_process_group(
                "gloo", init_method=f"file://{directory}/init", rank=0, world_size=1
            )
            try:
                logits = torch.randn(1, 2, 6)
                config = DistillationLossConfig(
                    loss_mode="forward_kl_topk",
                    use_policy_gradient=False,
                    topk_source="teacher",
                    topk=2,
                )
                mask = torch.tensor([[True, True]])
                logp = torch.full((1, 2, 2), -2.0)
                with self.assertRaisesRegex(ValueError, "Student effective vocabulary"):
                    compute_vocab_parallel_distribution_loss(
                        logits,
                        torch.tensor([[[0, 6], [1, 2]]]),
                        logp,
                        vocab_start=0,
                        vocab_end=6,
                        vocab_size=6,
                        tp_group=dist.group.WORLD,
                        config=config,
                        valid_mask=mask,
                    )
                with self.assertRaisesRegex(ValueError, "unique IDs"):
                    compute_vocab_parallel_distribution_loss(
                        logits,
                        torch.tensor([[[2, 2], [1, 3]]]),
                        logp,
                        vocab_start=0,
                        vocab_end=6,
                        vocab_size=6,
                        tp_group=dist.group.WORLD,
                        config=config,
                        valid_mask=mask,
                    )
            finally:
                dist.destroy_process_group()

    def test_install_distillation_head_generalizes_and_warns_on_fallback(self):
        from types import SimpleNamespace

        from transformers import MistralConfig, MistralForCausalLM

        from rlinf.workers.actor.distillation import (
            DistillationHead,
            install_distillation_head,
        )

        cfg = MistralConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            attn_implementation="eager",
        )
        model = MistralForCausalLM(cfg)
        head = install_distillation_head(model)
        self.assertIsInstance(head, DistillationHead)

        # Models with post-head softcapping fall back cleanly to dense logits.
        capped = MistralForCausalLM(cfg)
        capped.config.final_logit_softcapping = 30.0
        self.assertIsNone(install_distillation_head(capped))

        # Non-transformers modules fall back cleanly to dense logits.
        dummy = torch.nn.Linear(4, 4)
        dummy.config = SimpleNamespace(model_type="custom")
        self.assertIsNone(install_distillation_head(dummy))

    def test_chunked_qwen_head_matches_dense_gradients_with_ragged_ma_fsdp(self):
        from contextlib import nullcontext
        from copy import deepcopy
        from types import SimpleNamespace

        from torch.overrides import TorchFunctionMode
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from rlinf.workers.actor.distillation import install_distillation_head
        from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

        class RecordProjections(TorchFunctionMode):
            def __init__(self):
                self.rows = []

            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.nn.functional.linear and args[1].shape == (71, 16):
                    self.rows.append(args[0].numel() // 16)
                return func(*args, **(kwargs or {}))

        torch.manual_seed(17)
        cfg = Qwen3Config(
            vocab_size=71,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            tie_word_embeddings=True,
            attn_implementation="eager",
        )
        dense = Qwen3ForCausalLM(cfg)
        actor = object.__new__(MAFSDPActor)
        actor.model = deepcopy(dense)
        actor.distillation_head = install_distillation_head(actor.model)
        actor._distillation_vocab_size = cfg.vocab_size
        self.assertIs(
            actor.model.get_output_embeddings().weight,
            actor.model.get_input_embeddings().weight,
        )
        self.assertEqual(actor.model.state_dict().keys(), dense.state_dict().keys())
        actor.distillation_chunk_size = 2
        actor.amp_context = nullcontext()
        actor.torch_platform = SimpleNamespace(
            current_device=lambda: torch.device("cpu")
        )
        actor.cfg = SimpleNamespace(
            actor=SimpleNamespace(model=SimpleNamespace(encoder_seq_length=6)),
            algorithm=SimpleNamespace(sampling_params=SimpleNamespace(temperature=0.8)),
        )
        actor.enable_dynamic_batch_size = True
        actor.max_tokens_per_mbs = 16
        actor.tokenizer = SimpleNamespace(eos_token_id=0)
        actor.kl_beta = 0.0
        actor.entropy_op_type = "torch"
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 0]])
        positions = torch.arange(6).expand(2, -1)
        resp_mask = torch.tensor(
            [[0, 0, 1, 0, 1, 1], [0, 1, 1, 0, 1, 0]], dtype=torch.bool
        )
        teacher_mask = torch.tensor(
            [[0, 0, 0, 0, 1, 1], [0, 1, 1, 0, 1, 0]], dtype=torch.bool
        )
        batch = {
            "input_ids": [tokens[0], tokens[1, :5]],
            "position_ids": [positions[0], positions[1, :5]],
            "response_mask": [resp_mask[0], resp_mask[1, :5]],
            "teacher_valid_mask": [teacher_mask[0], teacher_mask[1, :5]],
        }
        teacher = torch.randn(2, 6, 71).log_softmax(-1)
        packed_ids = torch.cat([tokens[0], tokens[1, :5]]).unsqueeze(0)
        packed_pos = torch.cat([positions[0], positions[1, :5]]).unsqueeze(0)
        for mode, support in [
            ("k1", "sampled"),
            ("forward_kl_topk", "teacher"),
            ("forward_kl_topk", "student"),
        ]:
            with self.subTest(mode=mode, support=support):
                actor.model.zero_grad()
                dense.zero_grad()
                dense_z = (
                    dense(
                        input_ids=packed_ids, position_ids=packed_pos, use_cache=False
                    ).logits[0]
                    / 0.8
                )
                task = support == "student"
                mask = resp_mask & teacher_mask
                rows, cols = (resp_mask if task else mask).nonzero(as_tuple=True)
                z = dense_z[rows * 6 + cols - 1]
                logp = z.log_softmax(-1).gather(1, tokens[rows, cols, None]).squeeze(1)
                actor.distillation_plan = DistillationPlan(
                    canonical_loss_mode=mode,
                    need_task_rewards=task,
                    need_entropy=task,
                    need_current_logprobs=mode == "k1" or task,
                )
                config = DistillationLossConfig(
                    loss_mode=mode,
                    topk=64,
                    topk_source="teacher" if support == "sampled" else support,
                    use_policy_gradient=mode == "k1",
                )
                actor.distillation_loss_config = config
                if mode == "k1":
                    t_lp = teacher.gather(-1, tokens.unsqueeze(-1))
                    batch["teacher_logprobs"] = [t_lp[0], t_lp[1, :5]]
                    batch.pop("teacher_token_ids", None)
                    reference = logp
                else:
                    ids = teacher.topk(64).indices
                    if support == "student":
                        ids[rows, cols] = z.detach().topk(64).indices
                    t_lp = teacher.gather(-1, ids)
                    batch["teacher_token_ids"] = [ids[0], ids[1, :5]]
                    batch["teacher_logprobs"] = [t_lp[0], t_lp[1, :5]]
                    output = compute_distribution_loss(
                        z,
                        ids[rows, cols],
                        t_lp[rows, cols],
                        config,
                        valid_mask=mask[rows, cols],
                    )
                    reference = output.distribution_losses
                    if task:
                        reference = (
                            reference
                            + logp
                            - (z.softmax(-1) * z.log_softmax(-1)).sum(-1)
                        )
                with RecordProjections() as calls:
                    actual = actor.forward_training_batch(batch)
                    self.assertEqual(
                        calls.rows,
                        [2] * (len(rows) // 2) + ([1] if len(rows) % 2 else []),
                    )
                    values = (
                        actual.logprobs if mode == "k1" else actual.distribution_losses
                    )
                    if task:
                        values = values + actual.logprobs + actual.entropy
                    torch.testing.assert_close(values[rows, cols], reference)
                values.sum().backward()
                reference.sum().backward()
                for (name, parameter), (_, expected) in zip(
                    actor.model.named_parameters(),
                    dense.named_parameters(),
                    strict=True,
                ):
                    torch.testing.assert_close(
                        parameter.grad, expected.grad, atol=2e-5, rtol=2e-4, msg=name
                    )

    def test_two_rank_vocab_parallel_values_and_gradients(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_tp_process, args=(directory + "/init",), nprocs=2, join=True)

    def test_two_rank_filtered_batches_skip_before_target_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _empty_rank_process, args=(directory + "/init",), nprocs=2, join=True
            )

    def test_ma_fsdp_actor_reports_staleness_metrics(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest import mock

        from omegaconf import OmegaConf

        from rlinf.data.schema.reasoning_results import DynamicRolloutResult
        from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

        actor = object.__new__(MAFSDPActor)
        actor.is_pipeline = False
        actor.distillation_plan = DistillationPlan()
        actor.loss_scale_fns = []
        actor.pack_traj = False
        actor.lr_sched_sync_with_optim = True
        actor.torch_platform = SimpleNamespace(
            current_device=lambda: torch.device("cpu")
        )
        actor.model = SimpleNamespace(train=lambda: None)
        actor.worker_timer = lambda: nullcontext()
        actor._load_weight_and_optimizer = lambda: None
        actor.cfg = OmegaConf.create(
            {
                "data": {"rollout_batch_size": 1},
                "algorithm": {
                    "group_size": 1,
                    "n_minibatches": 1,
                    "loss_agg_func": "token-mean",
                    "normalize_advantages": False,
                    "shuffle_rollout": False,
                },
                "actor": {"micro_batch_size": 1, "seed": 1},
            }
        )
        result = DynamicRolloutResult(
            num_sequence=1,
            group_size=1,
            input_ids=[[1, 2, 3, 4]],
            prompt_lengths=[2],
            response_lengths=[2],
            is_end=[True],
            rewards=[1.0],
            idx_to_traj=[0],
            version_start=[2],
            version_end=[3],
            group_id=7,
        )
        fake_batch = {
            "input_ids": [torch.tensor([1, 2, 3, 4])],
            "response_mask": [torch.tensor([False, False, True, True])],
            "rollout_logprobs": [torch.tensor([0.0, 0.0, -0.5, -0.4])],
            "advantages": [torch.tensor([0.0, 0.0, 1.0, 1.0])],
            "idx_to_traj": [0],
        }
        actor.get_step_batch = lambda _channel: (fake_batch, [result])
        actor.compute_advantages_and_returns = lambda batch: batch
        actor._compute_rollout_metrics = lambda _batch: {"response_length": 2.0}
        actor.get_rollout_metrics_group = lambda _batch: "dp_group"
        actor.training_step = lambda batch: {"actor/loss": 0.0}

        def _fake_all_gather(output, obj, group=None):
            output[0] = obj

        with (
            mock.patch("torch.distributed.get_world_size", return_value=1),
            mock.patch("torch.distributed.get_rank", return_value=0),
            mock.patch(
                "torch.distributed.all_gather_object", side_effect=_fake_all_gather
            ),
            mock.patch(
                "rlinf.workers.actor.ma_fsdp_actor_worker.restore_source_dp_normalization"
            ),
            mock.patch(
                "rlinf.workers.actor.ma_fsdp_actor_worker.pad_actor_batch_rows",
                side_effect=lambda batch, *_args: batch,
            ),
        ):
            rollout_metrics, training_metrics = actor.run_training(
                input_channel=None, version=5
            )
        self.assertEqual(training_metrics, [{"actor/loss": 0.0}])
        self.assertEqual(rollout_metrics["response_length"], 2.0)
        self.assertEqual(rollout_metrics["data_staleness/mean"], 3.0)
        self.assertEqual(rollout_metrics["version_span/mean"], 1.0)
        self.assertEqual(rollout_metrics["queue_steps/mean"], 2.0)


def _runner_with_empty_distillation_batch(runner_cls):
    from unittest.mock import Mock

    from omegaconf import OmegaConf

    from rlinf.utils.distributed import ScopedTimer
    from rlinf.utils.timers import Timer

    runner = runner_cls.__new__(runner_cls)
    runner.cfg = OmegaConf.create(
        {
            "runner": {"max_epochs": 1, "val_check_interval": -1, "save_interval": -1},
            "algorithm": {"n_minibatches": 1, "group_size": 1},
            "actor": {"training_backend": "megatron"},
            "distillation": {},
        }
    )
    runner.distillation_plan = DistillationPlan(enabled=True, teacher_keys=("default",))
    runner.global_steps = 0
    runner.max_steps = 1
    runner.timer = ScopedTimer(trace=False)
    runner.run_timer = Timer(None)
    runner.metric_logger = Mock()
    runner.rollout = Mock()
    runner.agent_loop = Mock()
    runner.actor = Mock()
    runner.tool_workers = {}
    runner.solid_rollouts = {}
    runner.dataloader_channel = Mock()
    runner.rollout_channel = Mock()
    runner.teacher_runtime = Mock()
    runner.teacher_runtime.take_metrics.return_value = {"teacher/tokens": 0.0}
    actor_handle = runner.actor.run_training.return_value
    actor_handle.done.return_value = True
    actor_handle.wait.return_value = [({"skipped_empty_batch": 1.0}, None)]
    actor_handle.consume_duration.return_value = 0.0
    return runner


def test_agent_runner_logs_empty_distillation_batch():
    from types import SimpleNamespace

    from rlinf.runners.agent_runner import AgentRunner

    runner = _runner_with_empty_distillation_batch(AgentRunner)
    runner.num_steps_per_epoch = runner.batch_split_num = 1
    runner.train_dataloader = [
        {
            "prompt": torch.tensor([[1]]),
            "length": torch.tensor([1]),
            "answer": ["answer"],
            "image_data": [None],
            "multi_modal_inputs": [None],
        }
    ]
    runner.component_placement = SimpleNamespace(is_collocated=True, is_auto=False)
    runner.has_dedicated_actor_inference = False
    runner.has_dedicated_critic_inference = False
    runner.generate_input_channel = runner.generate_output_channel = None
    runner.is_pipeline = runner.recompute_logprobs = False
    runner.reward = None
    rollout_handle = runner.agent_loop.run_agentloop_rollout.return_value
    rollout_handle.wait.return_value = [{"agent/groups": 1}]
    rollout_handle.consume_duration.return_value = 0.0

    runner.run()

    runner.metric_logger.log.assert_any_call({"rollout/skipped_empty_batch": 1.0}, 0)
    assert not any(
        key.startswith("train/")
        for args, _ in runner.metric_logger.log.call_args_list
        for key in args[0]
    )
    runner.metric_logger.finish.assert_called_once()


@pytest.mark.parametrize(
    ("initial_step", "save_interval", "saves_checkpoint", "token_batch"),
    [
        (0, 1, False, False),
        (1, 2, True, False),
        (1, 1, False, False),
        (1, -1, False, False),
        (0, 1, False, True),
    ],
)
def test_async_agent_runner_retries_empty_distillation_batch(
    monkeypatch, initial_step, save_interval, saves_checkpoint, token_batch
):
    import asyncio
    from unittest.mock import Mock, call

    from rlinf.runners import async_agent_runner

    runner = _runner_with_empty_distillation_batch(async_agent_runner.AsyncAgentRunner)
    runner.global_steps = initial_step
    runner.max_steps = initial_step + 1
    runner.cfg.runner.save_interval = save_interval
    runner.cfg.runner.output_dir = "unused"
    runner.cfg.runner.experiment_name = "distillation"
    runner.run_timer = Mock()
    runner.run_timer.is_finished.side_effect = [False, True]
    runner._rollout_loaded_versions = {0: initial_step}
    runner.pause_mode = "retract"
    runner.generate_input_channel = Mock()
    runner.generate_output_channel = Mock()
    runner.agent_output_channel = Mock()
    runner.agent_metric_channel = asyncio.Queue()
    runner.agent_metric_channel.put_nowait(
        {"bucket": None, "metrics": {"__sum__/agent/groups": 1}}
    )
    runner.agent_loop.pop_idle_stats.return_value.wait.return_value = [(1.0, 2.0)]
    runner.agent_loop.num_inflight_groups.return_value.wait.return_value = [0]
    runner.rollout_buffer = Mock()
    runner.rollout_buffer.get_metrics.return_value.wait.return_value = [
        dict.fromkeys(
            (
                "size",
                "inflight_groups",
                "inflight_group_limit",
                "issued_groups",
                "batch_issue_versions",
                "batch_oldest_issue_version_ratio",
                "admission_wait_buffer_full",
                "admission_wait_inflight_limit",
                "dropped_groups",
                "repeatedly_dropped_prompts",
            ),
            0,
        )
    ]
    teacher_metrics = {}
    if token_batch:
        runner.cfg.rollout_buffer = {"token_batch": {"enabled": True}}
        teacher_metrics = {
            f"{teacher}/{metric}": value
            for teacher in ("tooluse", "math")
            for value, metric in enumerate(
                (
                    "buffered_tokens",
                    "inflight_groups",
                    "est_inflight_tokens",
                    "ema_tokens_per_group",
                    "released_tokens",
                    "released_groups",
                    "split_count",
                    "credit_tokens",
                ),
                start=1,
            )
        }
        runner.rollout_buffer.get_metrics.return_value.wait.return_value[0].update(
            teacher_metrics
        )
    server = Mock()
    server.get_metrics.return_value.wait.return_value = [
        {
            "session_server/forward_count": 1,
            "session_server/forward_time_total_s": 0.25,
        }
    ]
    runner._session_servers = None if token_batch else [server]
    runner._session_router = Mock()
    runner._session_serve_handles = []
    runner._session_payload_channels = []
    progress = Mock()
    monkeypatch.setattr(async_agent_runner, "tqdm", Mock(return_value=progress))

    runner.run()

    assert runner.global_steps == initial_step
    release_calls = runner.rollout_buffer.release_batch.call_args_list
    assert release_calls == [call(version=initial_step)] * 2
    assert runner.rollout_buffer.finish_skipped_batch.call_args_list == [call()] * 2
    assert runner.rollout_buffer.finish_skipped_batch.return_value.wait.call_count == 2
    assert runner.actor.run_training.call_count == 2
    runner.rollout.sync_model_from_actor.assert_called_once_with(version=initial_step)
    runner.rollout_buffer.set_loaded_versions.assert_called_once_with({0: initial_step})
    if not token_batch:
        server.set_loaded_versions.assert_called_once_with({0: initial_step})
    if saves_checkpoint:
        path = f"unused/distillation/checkpoints/global_step_{initial_step}"
        runner.actor.save_checkpoint.assert_called_once_with(
            f"{path}/actor", initial_step
        )
        runner.rollout_buffer.save_checkpoint.assert_called_once_with(
            f"{path}/data", runner.teacher_runtime.manifest
        )
    else:
        runner.actor.save_checkpoint.assert_not_called()
        runner.rollout_buffer.save_checkpoint.assert_not_called()
    progress.update.assert_not_called()
    runner.metric_logger.finish.assert_called_once()
    assert runner.actor.run_training.return_value.consume_duration.call_count == 2
    assert runner.agent_loop.pop_idle_stats.call_count == 2
    assert runner.rollout_buffer.get_metrics.call_count == 2
    assert server.get_metrics.call_count == (0 if token_batch else 2)
    assert runner.teacher_runtime.take_metrics.call_count == 2
    runner.metric_logger.log.assert_any_call({"agent/groups": 1}, initial_step)
    runner.metric_logger.log.assert_any_call({"teacher/tokens": 0.0}, initial_step)
    assert runner.timer.consume_durations() == {}

    skipped_steps = []
    for (metrics, step), _ in runner.metric_logger.log.call_args_list:
        if metrics.get("rollout/skipped_empty_batch") == 1.0:
            skipped_steps.append(step)
            assert metrics["rollout/agent_loop_idle_ratio"] == 0.5
            if not token_batch:
                assert metrics["rollout/session_server/forward_time_avg_s"] == 0.25
            for key, value in teacher_metrics.items():
                assert metrics[f"rollout/buffer/{key}"] == value
    assert skipped_steps == [initial_step] * 2


@pytest.mark.parametrize(
    ("greedy", "temperature", "error"),
    [(True, 1.0, "untruncated categorical sampling"), (False, 0.5, "temperatures")],
)
def test_mc_sampler_validates_before_sampling(monkeypatch, greedy, temperature, error):
    from types import SimpleNamespace

    sglang_sampler = pytest.importorskip("sglang.srt.layers.sampler")
    from rlinf.hybrid_engines.sglang.common.mc_sampler import MCSampler

    def unexpected_sampling(*args):
        pytest.fail("SGLang sampling started before MC-K validation")

    monkeypatch.setattr(sglang_sampler.Sampler, "__init__", torch.nn.Module.__init__)
    monkeypatch.setattr(sglang_sampler.Sampler, "forward", unexpected_sampling)
    sampler = MCSampler(mc_k=2, effective_vocab_size=2)
    sampling_info = SimpleNamespace(
        is_all_greedy=greedy,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        temperatures=torch.tensor([[temperature]]),
    )

    with pytest.raises(ValueError, match=error):
        sampler.forward(None, sampling_info, True, [], [], None)


@pytest.mark.parametrize("backend", ["fsdp", "megatron"])
def test_actor_inference_forwards_empty_distillation_batch(backend):
    from types import SimpleNamespace
    from unittest.mock import Mock

    if backend == "fsdp":
        from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

        actor = MAFSDPActor.__new__(MAFSDPActor)
        actor.is_pipeline = False
    else:
        pytest.importorskip("megatron.core")
        pytest.importorskip("megatron.training")
        from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

        actor = MAMegatronActor.__new__(MAMegatronActor)
        actor.scheduler_offload_sync = Mock()

    actor._timer_metrics = {}
    actor.distillation_plan = DistillationPlan(enabled=True)
    batch, results = {"input_ids": []}, [object(), object()]
    actor.get_step_batch = Mock(return_value=(batch, results))
    actor.prepare_distillation_targets = Mock(return_value=None)
    actor._load_weight_and_optimizer = Mock()
    actor.inference_step = Mock()
    input_channel = Mock()
    forwarded = []
    output_channel = SimpleNamespace(is_local=True, put=forwarded.append)

    actor.run_inference(input_channel, output_channel, compute_ref_logprobs=True)

    actor.prepare_distillation_targets.assert_called_once_with(batch)
    actor._load_weight_and_optimizer.assert_not_called()
    actor.inference_step.assert_not_called()
    if backend == "megatron":
        actor.scheduler_offload_sync.assert_not_called()
    assert actor.pop_execution_time("run_inference") >= 0.0
    assert forwarded == results


def _make_token_targets(target_format, token_ids, prompt, response_mask):
    vocab_size = max(token_ids) + 1
    width = {"sampled": 1, "sparse": vocab_size, "full": vocab_size, "mc": 4}[
        target_format
    ]
    length = len(token_ids)
    logprobs = -torch.arange(1, length * width + 1, dtype=torch.float32).view(
        length, width
    )
    ids = torch.tensor(token_ids)[:, None].expand(-1, width).clone()
    if target_format == "sparse":
        ids = torch.arange(width).expand(length, -1)
    padding = None
    if target_format in {"full", "sparse"}:
        scores = torch.cat((logprobs, logprobs[:, :1]), dim=-1).log_softmax(-1)
        logprobs, padding = scores[:, :-1], scores[:, -1]
    return TeacherTargets(
        request_id=f"sample/{prompt}",
        teacher_key="math",
        model_fingerprint="model",
        target_format=target_format,
        student_policy_version=None,
        token_ids=None if target_format == "full" else ids,
        logprobs=logprobs,
        valid_mask=torch.tensor([False] * prompt + response_mask, dtype=torch.bool),
        context=SampleContext(
            group_id="group", sample_id="sample", teacher_key="math", teacher_index=0
        ),
        behavior_logprobs=logprobs - 1 if target_format == "mc" else None,
        teacher_padding_logprob=padding,
    )


@pytest.mark.parametrize("target_format", ["sampled", "sparse", "full", "mc"])
def test_teacher_targets_slice_and_mask_keep_positions(target_format):
    targets = _make_token_targets(
        target_format, list(range(7)), 2, [True, False, True, True, False]
    )
    original_mask = targets.valid_mask.clone()
    head = targets.slice_head(5)
    tail = targets.mask_prefix(5)
    ragged = teacher_targets_to_batch(
        [head, tail], [2, 5], [3, 2], None, response_only=False
    )
    padded = teacher_targets_to_batch(
        [head, tail], [2, 5], [3, 2], 3, response_only=True
    )
    for attr, batch_key in (
        ("logprobs", "teacher_logprobs"),
        ("valid_mask", "teacher_valid_mask"),
        ("token_ids", "teacher_token_ids"),
        ("teacher_padding_logprob", "teacher_padding_logprob"),
        ("behavior_logprobs", "distillation_behavior_logprobs"),
    ):
        original = getattr(targets, attr)
        head_row = getattr(head, attr)
        tail_row = getattr(tail, attr)
        if original is None:
            assert head_row is None and tail_row is None
            continue
        assert head_row.data_ptr() == original.data_ptr()
        torch.testing.assert_close(head_row, original[:5])
        if attr == "valid_mask":
            assert tail_row.data_ptr() != original.data_ptr()
            assert not (head_row & tail_row[:5]).any()
            torch.testing.assert_close(torch.cat((head_row, tail_row[5:])), original)
        else:
            assert tail_row is original
        torch.testing.assert_close(ragged[batch_key][0], head_row)
        torch.testing.assert_close(ragged[batch_key][1], tail_row)
        torch.testing.assert_close(padded[batch_key][0], head_row[2:])
        torch.testing.assert_close(padded[batch_key][1, :2], tail_row[5:])
    assert head.context is targets.context and tail.context is targets.context
    torch.testing.assert_close(targets.valid_mask, original_mask)
    torch.testing.assert_close(targets.mask_prefix(0).valid_mask, original_mask)
    assert not targets.mask_prefix(7).valid_mask.any()
    torch.testing.assert_close(targets.slice_head(7).logprobs, targets.logprobs)
    for end in (0, -1, 8):
        with pytest.raises(ValueError, match="slice end"):
            targets.slice_head(end)
    for prefix in (-1, 8):
        with pytest.raises(ValueError, match="prefix length"):
            targets.mask_prefix(prefix)


def _make_token_rollout(turns):
    input_ids = [list(range(prompt + len(mask))) for prompt, mask in turns]
    rows = [torch.arange(len(ids), dtype=torch.float32) for ids in input_ids]
    return DynamicRolloutResult(
        num_sequence=len(turns),
        group_size=1,
        idx_to_traj=[0] * len(turns),
        input_ids=input_ids,
        prompt_lengths=[prompt for prompt, _ in turns],
        response_lengths=[len(mask) for _, mask in turns],
        is_end=[False] * (len(turns) - 1) + [True],
        teacher_targets=[
            _make_token_targets("mc", ids, prompt, mask)
            for ids, (prompt, mask) in zip(input_ids, turns)
        ],
        rollout_logprobs=[
            row[prompt:].tolist() for row, (prompt, _) in zip(rows, turns)
        ],
        recomputed_logprobs=[row + 1 for row in rows],
        ref_logprobs=[row + 2 for row in rows],
        values=[row + 3 for row in rows],
        returns=[row + 4 for row in rows],
        advantages=[row + 5 for row in rows],
        rewards=[1.0] * len(turns),
        version_start=[10 + i for i in range(len(turns))],
        version_end=[11 + i for i in range(len(turns))],
        group_id=7,
        task_name="math",
        extra_fields_train={"turn": list(range(len(turns)))},
        extra_fields_turn={"text": [f"turn {i}" for i in range(len(turns))]},
        extra_fields_traj={"score": [1.0]},
        extra_fields_group={"answer": "42"},
    )


@pytest.mark.parametrize("backend", ["fsdp", "megatron"])
@pytest.mark.parametrize("is_local", [False, True])
def test_actor_receives_one_token_batch_shard(monkeypatch, backend, is_local):
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    if backend == "fsdp":
        from rlinf.workers.actor import ma_fsdp_actor_worker as worker_module

        actor = object.__new__(worker_module.MAFSDPActor)
        monkeypatch.setattr(dist, "get_rank", lambda: 2)
    else:
        pytest.importorskip("megatron.training")
        from rlinf.workers import megatron_worker as worker_module
        from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

        actor = object.__new__(MAMegatronActor)
        actor.is_data_io_rank = True
        actor._group_name = "Actor"
        actor._timer_metrics = {}
        monkeypatch.setattr(
            worker_module,
            "parallel_state",
            SimpleNamespace(
                get_data_parallel_rank=lambda: 2,
                _MODEL_PARALLEL_GLOBAL_RANKS=[2, 3],
                _CONTEXT_PARALLEL_GLOBAL_RANKS=[2, 4],
            ),
        )
        actor.broadcast = Mock(side_effect=lambda results, *, groups: results)
    balance = Mock(side_effect=AssertionError("The buffer already balanced the shard"))
    monkeypatch.setattr(worker_module, "balance_rollout_groups", balance)
    actor.enable_dp_load_balance = True
    actor.cfg = OmegaConf.create(
        {
            "algorithm": {"group_size": 1},
            "rollout_buffer": {"token_batch": {"enabled": True}},
        }
    )
    results = [
        _make_token_rollout([(2, [True]), (4, [True, False])]),
        _make_token_rollout([(2, [True, True])]),
    ]
    shard = RolloutBatchShard(results=results)
    channel = SimpleNamespace(is_local=is_local, get=Mock(side_effect=[shard]))

    batch, received = actor.get_step_batch(channel)

    channel.get.assert_called_once_with()
    balance.assert_not_called()
    assert received is results
    assert batch["idx_to_traj"] == [0, 0, 1]
    assert [row.tolist() for row in batch["input_ids"]] == [
        ids for result in results for ids in result.input_ids
    ]
    assert sum(mask.sum().item() for mask in batch["teacher_valid_mask"]) == 4
    if is_local:
        assert "extra:source_dp" not in batch
    else:
        assert batch["extra:source_dp"].tolist() == [2, 2, 2]
        assert [r.extra_fields_train["source_dp"] for r in results] == [[2, 2], [2]]
    if backend == "megatron" and not is_local:
        assert actor.broadcast.call_args_list == [
            call(results, groups=[("Actor", [2, 3])]),
            call(results, groups=[("Actor", [2, 4])]),
        ]
        actor.is_data_io_rank = False
        actor.broadcast.side_effect = [results, results]
        peer_batch, peer_results = actor.get_step_batch(channel)
        channel.get.assert_called_once_with()
        assert peer_results is results
        assert peer_batch["extra:source_dp"].tolist() == [2, 2, 2]

    invalid_channel = SimpleNamespace(is_local=True, get=Mock(return_value=results[0]))
    with pytest.raises(
        TypeError, match="Expected RolloutBatchShard, got DynamicRolloutResult"
    ):
        actor.get_step_batch(invalid_channel)


def test_token_rollout_split_single_turn():
    source = _make_token_rollout([(2, [False, True, False, True])])
    assert source.teacher_key() == "math"
    assert source.valid_token_counts() == [2]
    head, tail = source.split_by_valid_tokens(1)
    assert head.input_ids == [list(range(4))]
    assert tail.input_ids[0] is source.input_ids[0]
    assert head.prompt_lengths == [2] and head.response_lengths == [2]
    assert tail.prompt_lengths == [4] and tail.response_lengths == [2]
    assert head.is_end == [False] and tail.is_end == [True]
    assert head.rollout_logprobs == [[2.0, 3.0]]
    assert tail.rollout_logprobs == [[4.0, 5.0]]
    for name in (
        "recomputed_logprobs",
        "ref_logprobs",
        "advantages",
        "values",
        "returns",
    ):
        original = getattr(source, name)[0]
        torch.testing.assert_close(getattr(head, name)[0], original[:4])
        assert getattr(tail, name)[0] is original
    assert head.valid_token_counts() == tail.valid_token_counts() == [1]
    assert source.is_end == [True] and source.response_lengths == [4]
    assert source.split_by_valid_tokens(2) == (source, None)
    with pytest.raises(ValueError, match="positive integer token_budget"):
        source.split_by_valid_tokens(0)
    with pytest.raises(ValueError, match="group_size=1"):
        replace(source, group_size=2).split_by_valid_tokens(1)


def test_token_rollout_split_without_targets():
    from rlinf.data.schema.distillation import TeacherScoreRequest

    request = TeacherScoreRequest(
        request_id="sample/0",
        sample_id="sample",
        group_id="group",
        teacher_key="math",
        input_ids=(1, 2, 3, 4),
        response_mask=(False, True, True, True),
        topk=1,
        tokenizer_fingerprint="tokenizer",
        selected_token_ids=((1,), (2,), (3,), (4,)),
        student_policy_version="1",
    )
    source = DynamicRolloutResult(
        group_size=1,
        num_sequence=1,
        idx_to_traj=[0],
        input_ids=[[1, 2, 3, 4]],
        prompt_lengths=[1],
        response_lengths=[3],
        is_end=[True],
        teacher_requests=[request],
    )
    assert source.teacher_key() is None
    assert source.valid_token_counts() == [3]
    head, tail = source.split_by_valid_tokens(2)
    assert head.input_ids == [[1, 2, 3]]
    assert tail.input_ids == [[1, 2, 3, 4]]
    assert tail.prompt_lengths == [3]
    assert head.teacher_targets is None and tail.teacher_targets is None
    assert head.total_valid_tokens() == 2 and tail.total_valid_tokens() == 1
    head_request, tail_request = head.teacher_requests[0], tail.teacher_requests[0]
    assert (
        len({request.request_id, head_request.request_id, tail_request.request_id}) == 3
    )
    assert head_request.input_ids == (1, 2, 3)
    assert head_request.selected_token_ids == ((1,), (2,), (3,))
    assert tail_request.input_ids == request.input_ids
    assert tail_request.response_mask == (False, False, False, True)
    head_request.validate(vocab_size=5)
    tail_request.validate(vocab_size=5)


@pytest.mark.parametrize(
    ("budget", "head_positions", "tail_positions", "head_length", "tail_prompt"),
    [(2, [2, 4], [6, 8, 9, 12, 13], 5, 6), (4, [2, 4, 6, 8], [9, 12, 13], 9, 9)],
)
def test_token_rollout_split_and_pack_turns(
    budget, head_positions, tail_positions, head_length, tail_prompt
):
    source = _make_token_rollout(
        [
            (2, [True, False, True]),
            (6, [True, False, True, True]),
            (11, [False, True, True]),
        ]
    )
    assert source.valid_token_counts() == [2, 3, 2]
    head, tail = source.split_by_valid_tokens(budget)
    assert head.total_valid_tokens() == budget
    assert (
        head.total_valid_tokens() + tail.total_valid_tokens()
        == source.total_valid_tokens()
    )
    assert head.version_start == source.version_start[: head.num_sequence]
    assert tail.version_end == source.version_end[-tail.num_sequence :]
    assert head.extra_fields_train == {"turn": list(range(head.num_sequence))}
    assert tail.extra_fields_turn == {"text": ["turn 1", "turn 2"]}
    assert tail.input_ids[0] is source.input_ids[1]
    for result in (head, tail):
        assert result.idx_to_traj == [0] * result.num_sequence
        assert result.rewards == [1.0] * result.num_sequence
        assert (result.group_id, result.task_name) == (7, "math")
        assert result.extra_fields_traj == source.extra_fields_traj
        assert result.extra_fields_group == source.extra_fields_group

    packed_source = DynamicRolloutResult.pack_traj_batch({}, source.to_actor_batch())
    assert len(packed_source["input_ids"]) == 1
    for result, positions, length, prompt in (
        (head, head_positions, head_length, 2),
        (tail, tail_positions, 14, tail_prompt),
    ):
        packed = DynamicRolloutResult.pack_traj_batch({}, result.to_actor_batch())
        assert packed["prompt_lengths"].tolist() == [prompt]
        assert packed["input_ids"][0].tolist() == list(range(length))
        valid = packed["response_mask"][0] & packed["teacher_valid_mask"][0]
        assert valid.nonzero(as_tuple=True)[0].tolist() == positions
        for key in (
            "teacher_logprobs",
            "teacher_token_ids",
            "distillation_behavior_logprobs",
            "rollout_logprobs",
            "recomputed_logprobs",
            "advantages",
            "values",
            "returns",
        ):
            torch.testing.assert_close(
                packed[key][0][valid], packed_source[key][0][positions]
            )
    assert (
        sorted(head_positions + tail_positions)
        == (packed_source["response_mask"][0] & packed_source["teacher_valid_mask"][0])
        .nonzero(as_tuple=True)[0]
        .tolist()
    )


def test_token_rollout_coalesces_group_fragments_in_prompt_order():
    source = _make_token_rollout(
        [(2, [True, True]), (5, [True, False, True]), (8, [True])]
    )
    first, later = source.split_by_valid_tokens(2)
    second, third = later.split_by_valid_tokens(2)
    second.extra_fields_group = {"answer": "intermediate", "model": "student"}
    anonymous = replace(first, group_id=None)
    other = replace(first, group_id=8)
    multi_trajectory = replace(first, group_size=2)
    message = StreamedTurnResult(group_id=7, turn_index=2, result=third)
    completion = GroupCompleted(group_id=7, num_emitted_turns=3)
    assert message.group_id == completion.group_id
    assert message.turn_index + 1 == completion.num_emitted_turns
    shard = RolloutBatchShard(
        results=[message.result, anonymous, other, first, second, multi_trajectory]
    )
    merged, unmatched, other_group, unmatched_multi = (
        DynamicRolloutResult.coalesce_by_group(shard.results)
    )
    assert (
        unmatched is anonymous
        and other_group is other
        and unmatched_multi is multi_trajectory
    )
    assert merged.group_size == 1 and merged.idx_to_traj == [0, 0, 0]
    assert merged.input_ids == source.input_ids
    assert merged.prompt_lengths == source.prompt_lengths
    assert merged.response_lengths == source.response_lengths
    assert merged.version_start == source.version_start
    assert merged.version_end == source.version_end
    assert merged.extra_fields_turn == source.extra_fields_turn
    assert merged.extra_fields_train == source.extra_fields_train
    assert merged.extra_fields_traj == source.extra_fields_traj
    assert merged.extra_fields_group == {"answer": "42", "model": "student"}
    assert merged.rewards == source.rewards
    assert first.rewards == second.rewards == third.rewards == [1.0]
    expected = DynamicRolloutResult.pack_traj_batch({}, source.to_actor_batch())
    packed = DynamicRolloutResult.pack_traj_batch({}, merged.to_actor_batch())
    assert len(packed["input_ids"]) == 1
    torch.testing.assert_close(packed, expected)
    tagged = replace(first, extra_fields_train={"turn": [9]})
    tied = DynamicRolloutResult.coalesce_by_group([third, tagged, first])[0]
    assert tied.extra_fields_train == {"turn": [9, 0, 2]}


@pytest.fixture
def token_batch_cfg():
    return {
        "runner": {"execution_mode": "separate_async", "max_steps": 5},
        "algorithm": {
            "group_size": 1,
            "n_minibatches": 1,
            "loss_agg_func": "token-mean",
            "sampling_params": {"temperature": 1.0},
        },
        "distillation": {
            "enabled": True,
            "teacher_models": {
                "math": {"model_path": "math"},
                "tools": {"model_path": "tools"},
            },
        },
        "rollout_buffer": {
            "max_inflight_groups": 8,
            "token_batch": {"enabled": True, "target_tokens": 11},
        },
    }


def test_token_batch_config_derives_uniform_quotas(token_batch_cfg):
    cfg = token_batch_cfg
    plan = build_distillation_plan(cfg)
    token_batch = build_token_batch_config(cfg, plan, 4)
    assert token_batch.enabled and token_batch.target_tokens == 11
    assert token_batch.target_tokens_by_teacher == {"math": 6, "tools": 5}
    assert token_batch.max_buffered_tokens_by_teacher == {"math": 12, "tools": 10}
    assert token_batch.max_inflight_groups == 8
    assert token_batch.max_inflight_groups_by_teacher == {"math": 8, "tools": 8}
    assert token_batch.initial_tokens_per_group == 4096
    assert token_batch.min_tokens_per_group_estimate == 256
    assert token_batch.ema_alpha == 0.1
    assert token_batch.inflight_estimate_factor == 0.85
    assert token_batch.min_teacher_ratio_scale == 1.0
    assert token_batch.rebalance_credit is False
    assert token_batch.max_credit_ratio == 0.25
    with pytest.raises(FrozenInstanceError):
        token_batch.target_tokens = 1
    with pytest.raises(TypeError):
        token_batch.target_tokens_by_teacher["math"] = 1
    cfg["rollout_buffer"]["token_batch"]["enabled"] = False
    assert build_token_batch_config(cfg, DistillationPlan(), 0) == TokenBatchConfig()
    del cfg["rollout_buffer"]["token_batch"]
    assert build_token_batch_config(cfg, DistillationPlan(), 0) == TokenBatchConfig()


@pytest.mark.parametrize(
    ("ratios", "quota"),
    [
        (None, {"math": 6, "tools": 5}),
        ({"tools": 1, "math": 3}, {"math": 8, "tools": 3}),
        ({"math": 1e308, "tools": 1e308}, {"math": 6, "tools": 5}),
        ({"math": 1e-300, "tools": 1e300}, {"math": 1, "tools": 10}),
    ],
)
def test_token_batch_config_apportions_quotas_and_caps(token_batch_cfg, ratios, quota):
    cfg = OmegaConf.create(token_batch_cfg)
    cfg.algorithm.staleness_threshold = 2
    cfg.rollout_buffer.token_batch.merge_with(
        {
            "teacher_ratios": ratios,
            "max_inflight_groups": {"math": 3, "tools": 5},
            "initial_tokens_per_group": 1,
            "min_tokens_per_group_estimate": 1,
            "ema_alpha": 1.0,
            "inflight_estimate_factor": 1.0,
            "min_teacher_ratio_scale": 0.8,
            "rebalance_credit": True,
            "max_credit_ratio": 0.5,
        }
    )
    before = OmegaConf.to_container(cfg)
    plan = build_distillation_plan(cfg)
    token_batch = build_token_batch_config(cfg, plan, 4)
    capacity = {key: 3 * count for key, count in quota.items()}
    assert token_batch.target_tokens_by_teacher == quota
    assert sum(quota.values()) == token_batch.target_tokens
    assert token_batch.max_buffered_tokens_by_teacher == capacity
    assert token_batch.max_inflight_groups_by_teacher == {"math": 3, "tools": 5}
    assert (
        token_batch.initial_tokens_per_group
        == token_batch.min_tokens_per_group_estimate
        == 1
    )
    assert token_batch.rebalance_credit and token_batch.max_credit_ratio == 0.5
    assert OmegaConf.to_container(cfg) == before
    cfg.rollout_buffer.token_batch.max_buffered_tokens = capacity
    assert build_token_batch_config(cfg, plan, 4) == token_batch
    cfg.algorithm.staleness_threshold = None
    cfg.rollout_buffer.token_batch.max_buffered_tokens = 40
    assert build_token_batch_config(cfg, plan, 4).max_buffered_tokens_by_teacher == {
        "math": 40,
        "tools": 40,
    }


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("algorithm", "group_size", 2),
        ("algorithm", "group_size", 0),
        ("algorithm", "n_minibatches", 2),
        ("algorithm", "n_minibatches", 0),
        ("algorithm", "n_minibatches", True),
        ("algorithm", "n_minibatches", 1.0),
        ("algorithm", "use_valid_token_scale", True),
        ("algorithm", "use_valid_token_scale", None),
        ("algorithm", "use_valid_token_scale", 0),
        ("algorithm", "use_valid_token_scale", []),
        ("algorithm", "loss_agg_func", "seq-mean-token-mean"),
        ("algorithm", "loss_scales", [1]),
        ("algorithm", "staleness_threshold", -1),
        ("algorithm", "staleness_threshold", True),
        ("algorithm", "staleness_threshold", 1.5),
        ("runner", "max_steps", -1),
        ("runner", "max_steps", 0),
        ("runner", "max_steps", None),
        ("runner", "max_steps", 1.5),
        ("runner", "max_steps", float("inf")),
        ("runner", "max_steps", True),
        ("rollout_buffer", "max_inflight_groups", 0),
        ("rollout_buffer", "max_inflight_groups", None),
        ("rollout_buffer", "max_inflight_groups", True),
        ("rollout_buffer", "max_inflight_groups", 8.0),
        ("token_batch", "target_tokens", 0),
        ("token_batch", "target_tokens", True),
        ("token_batch", "target_tokens", 11.0),
        ("token_batch", "target_tokens", 1),
        ("token_batch", "teacher_ratios", [1, 1]),
        ("token_batch", "teacher_ratios", {"math": 1}),
        ("token_batch", "teacher_ratios", {"math": 1, "other": 1}),
        ("token_batch", "teacher_ratios", {"math": 0, "tools": 1}),
        ("token_batch", "teacher_ratios", {"math": True, "tools": 1}),
        ("token_batch", "teacher_ratios", {"math": float("inf"), "tools": 1}),
        ("token_batch", "teacher_ratios", {"math": float("nan"), "tools": 1}),
        ("token_batch", "teacher_ratios", {"math": "1", "tools": 1}),
        ("token_batch", "max_inflight_groups", 3),
        ("token_batch", "max_inflight_groups", {"math": 1}),
        ("token_batch", "max_inflight_groups", {"math": 0, "tools": 2}),
        ("token_batch", "max_inflight_groups", {"math": 9, "tools": 2}),
        ("token_batch", "max_inflight_groups", {"math": True, "tools": 2}),
        ("token_batch", "max_buffered_tokens", 5),
        ("token_batch", "max_buffered_tokens", True),
        ("token_batch", "max_buffered_tokens", {"math": 6}),
        ("token_batch", "max_buffered_tokens", {"math": 6, "tools": 4}),
        ("token_batch", "max_buffered_tokens", {"math": 6.0, "tools": 5}),
        ("token_batch", "min_tokens_per_group_estimate", 0),
        ("token_batch", "min_tokens_per_group_estimate", 1.5),
        ("token_batch", "initial_tokens_per_group", 255),
        ("token_batch", "initial_tokens_per_group", 4096.0),
        ("token_batch", "rebalance_credit", "true"),
        ("token_batch", "rebalance_credit", 1),
        *[
            ("token_batch", name, value)
            for name in (
                "ema_alpha",
                "inflight_estimate_factor",
                "min_teacher_ratio_scale",
            )
            for value in (0, -0.1, 1.1, float("inf"), float("nan"), True, "0.5")
        ],
        *[
            ("token_batch", "max_credit_ratio", value)
            for value in (-0.1, 0.6, float("inf"), float("nan"), True, "0.5")
        ],
    ],
)
def test_token_batch_config_rejects_invalid_fields(
    token_batch_cfg, section, key, value
):
    cfg = token_batch_cfg
    destination = (
        cfg["rollout_buffer"]["token_batch"]
        if section == "token_batch"
        else cfg[section]
    )
    destination[key] = value
    with pytest.raises(ValueError, match=rf"{key}.*found"):
        build_token_batch_config(cfg, build_distillation_plan(cfg), 2)


def test_token_batch_config_requires_supported_plan_and_placement(token_batch_cfg):
    cfg = token_batch_cfg
    plan = build_distillation_plan(cfg)
    for invalid, error in (
        (replace(plan, enabled=False), "distillation.enabled"),
        (replace(plan, separate_async=False), "runner.execution_mode"),
        (replace(plan, need_task_rewards=True), "use_task_rewards"),
        (replace(plan, teacher_keys=()), "at least one Teacher key"),
    ):
        with pytest.raises(ValueError, match=error):
            build_token_batch_config(cfg, invalid, 2)
    for invalid in (0, -1, 12):
        with pytest.raises(ValueError, match="data-parallel size"):
            build_token_batch_config(cfg, plan, invalid)
    cfg["algorithm"]["staleness_threshold"] = 1
    for capacity in (12, {"math": 12, "tools": 9}):
        cfg["rollout_buffer"]["token_batch"]["max_buffered_tokens"] = capacity
        with pytest.raises(ValueError, match="must equal.*staleness_threshold"):
            build_token_batch_config(cfg, plan, 2)
    cfg["session_server"] = {"enable": True}
    with pytest.raises(ValueError, match="session_server.enable"):
        build_token_batch_config(cfg, plan, 2)


def test_token_batch_config_breaks_equal_remainders_in_teacher_order(token_batch_cfg):
    cfg = token_batch_cfg
    cfg["rollout_buffer"]["token_batch"].update(
        target_tokens=5, teacher_ratios={"tools": 0.7, "math": 0.3}
    )
    token_batch = build_token_batch_config(cfg, build_distillation_plan(cfg), 2)
    assert token_batch.target_tokens_by_teacher == {"math": 2, "tools": 3}


@pytest.fixture
def token_batch_run_cfg(monkeypatch):
    from test_placement import create_fake_cluster

    import rlinf.config as config

    cfg = OmegaConf.load(
        Path(__file__).resolve().parents[2]
        / "examples/reasoning/config/math/qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang.yaml"
    )
    cfg.cluster.component_placement = {
        "actor": "0-1",
        "rollout,reward": "2-3",
        "teacher_default": "4-5",
    }
    cfg.rollout_buffer = {
        "max_buffered_groups": 1,
        "token_batch": {"enabled": True, "target_tokens": 31},
    }
    cluster = create_fake_cluster(1, 6)
    monkeypatch.setattr(config, "Cluster", lambda *args, **kwargs: cluster)
    return cfg


@pytest.mark.parametrize("batch_size", [None, 3])
@pytest.mark.parametrize("max_dropped", [None, 19])
def test_validate_cfg_derives_token_batch_buffer_limits(
    token_batch_run_cfg, batch_size, max_dropped
):
    from rlinf.config import validate_cfg

    cfg = token_batch_run_cfg
    cfg.data.rollout_batch_size = batch_size
    cfg.rollout_buffer.max_dropped_groups_per_step = max_dropped
    validate_cfg(cfg)
    assert cfg.rollout_buffer.max_inflight_groups == 10
    assert cfg.rollout_buffer.max_dropped_groups_per_step == (
        100 if max_dropped is None else max_dropped
    )
    assert cfg.rollout_buffer.max_buffered_groups == 1


def test_validate_cfg_warns_using_teacher_token_depth(token_batch_run_cfg, caplog):
    from rlinf.config import validate_cfg

    cfg = token_batch_run_cfg
    del cfg.data.rollout_batch_size
    cfg.rollout_buffer.max_inflight_groups = 7
    cfg.agentloop.max_actor_accept_staleness = 1
    validate_cfg(cfg)
    assert cfg.rollout_buffer.max_inflight_groups == 7
    assert cfg.rollout_buffer.max_dropped_groups_per_step == 70
    assert "Teacher 'default'" in caplog.text
    assert "62 buffered tokens / 31 target tokens" in caplog.text


@pytest.fixture
def megatron_token_batch_run_cfg(token_batch_run_cfg, monkeypatch):
    from test_placement import create_fake_cluster

    from rlinf import config

    cfg = token_batch_run_cfg
    megatron_example = OmegaConf.load(
        Path(__file__).resolve().parents[2]
        / "examples/agent/searchr1/config/train_qwen2.5_async.yaml"
    )
    cfg.actor = megatron_example.actor
    cfg.actor.model.tensor_model_parallel_size = 2
    cfg.cluster.component_placement = {
        "actor": "0-3",
        "rollout,reward": "4-5",
        "teacher_default": "6-7",
    }
    cfg.algorithm.training_batch_size_per_gpu = 3
    del cfg.data.rollout_batch_size
    cluster = create_fake_cluster(1, 8)
    monkeypatch.setattr(config, "Cluster", lambda *args, **kwargs: cluster)
    return cfg, cluster


def test_validate_cfg_initializes_megatron_token_batch_size(
    megatron_token_batch_run_cfg, tmp_path
):
    pytest.importorskip("megatron.core")
    pytest.importorskip("megatron.training")
    from transformers import Qwen3Config

    from rlinf import config

    cfg, _ = megatron_token_batch_run_cfg
    Qwen3Config(architectures=["Qwen3ForCausalLM"]).save_pretrained(tmp_path)
    cfg.rollout.model.model_path = str(tmp_path)

    cfg = config.validate_cfg(cfg)

    assert cfg.actor.global_batch_size == cfg.actor.megatron.global_batch_size == 6


def test_megatron_token_batch_size_uses_actor_data_parallel_size(
    megatron_token_batch_run_cfg,
):
    from rlinf import config
    from rlinf.utils.placement import ModelParallelComponentPlacement

    cfg, cluster = megatron_token_batch_run_cfg
    cfg.actor.micro_batch_size = cfg.algorithm.training_batch_size_per_gpu
    del cfg.algorithm.use_valid_token_scale
    placement = ModelParallelComponentPlacement(cfg, cluster)
    assert config._agent_actor_dp_size(cfg, placement) == 2

    config._validate_async_agent_cfg(cfg, placement, build_distillation_plan(cfg))

    assert cfg.actor.global_batch_size == cfg.actor.megatron.global_batch_size == 6
    assert cfg.algorithm.use_valid_token_scale is False


def test_searchr1_passes_actor_data_parallel_size_to_token_buffer(
    token_batch_run_cfg, monkeypatch
):
    from inspect import unwrap
    from unittest.mock import Mock

    from test_placement import create_fake_cluster

    from examples.agent.searchr1 import train
    from rlinf.scheduler import Worker
    from rlinf.scheduler.worker.worker_group import WorkerGroup
    from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

    def launch(group, cluster, *, name, placement_strategy):
        if name == "RolloutBuffer":
            return RolloutBufferWorker(
                *group._worker_cls_args, **group._worker_cls_kwargs
            )
        return group

    cluster = create_fake_cluster(1, 6)
    dataset = torch.utils.data.TensorDataset(torch.arange(1))
    runner = Mock()
    monkeypatch.setattr(train, "Cluster", lambda **kwargs: cluster)
    monkeypatch.setattr(train, "get_ma_actor_worker", lambda cfg: Worker)
    monkeypatch.setattr(train, "get_rollout_backend_worker", lambda cfg: Worker)
    monkeypatch.setattr(train, "hf_tokenizer", lambda path: None)
    monkeypatch.setattr(
        train, "create_reasoning_datasets", lambda cfg, tokenizer: (dataset, None)
    )
    monkeypatch.setattr(train, "launch_teacher_workers", lambda *args: Mock())
    monkeypatch.setattr(train, "AsyncAgentRunner", runner)
    monkeypatch.setattr(Worker, "__init__", lambda self: None)
    monkeypatch.setattr(WorkerGroup, "launch", launch)

    unwrap(train.main)(token_batch_run_cfg)

    rollout_buffer = runner.call_args.kwargs["rollout_buffer"]
    assert rollout_buffer.buffer.actor_dp_size == 2


def test_validate_cfg_rejects_token_batch_with_task_rewards(token_batch_run_cfg):
    from rlinf.config import validate_cfg

    cfg = token_batch_run_cfg
    cfg.distillation.distillation_loss.use_task_rewards = True
    with pytest.raises(ValueError, match="use_task_rewards=False, found True"):
        validate_cfg(cfg)


def test_validate_cfg_rejects_bad_token_batch_and_keeps_group_validation(
    token_batch_run_cfg,
):
    from rlinf.config import validate_cfg

    cfg = token_batch_run_cfg
    cfg.data.rollout_batch_size = 4
    cfg.rollout_buffer.token_batch.target_tokens = 1
    with pytest.raises(ValueError, match=r"target_tokens.*data-parallel size \(2\)"):
        validate_cfg(cfg)

    cfg.rollout_buffer.token_batch.enabled = False
    with pytest.raises(ValueError, match="max_buffered_groups must equal"):
        validate_cfg(cfg)
    cfg.rollout_buffer.max_buffered_groups = 8
    cfg.rollout_buffer.max_dropped_groups_per_step = None
    validate_cfg(cfg)
    assert cfg.rollout_buffer.max_dropped_groups_per_step == 40


def test_async_mopd_example_token_batch_config(monkeypatch, tmp_path):
    from hydra import compose, initialize_config_dir
    from test_placement import create_fake_cluster

    import rlinf.config as config
    from rlinf.utils.placement import ModelParallelComponentPlacement

    config_dir = Path(__file__).resolve().parents[2] / "examples/agent/envscaler/config"
    monkeypatch.setenv("ENVSCALER_ROOT", str(tmp_path))
    cluster = create_fake_cluster(1, 8)
    monkeypatch.setattr(config, "Cluster", lambda *args, **kwargs: cluster)
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        cfg = compose(config_name="train_qwen3_8b_async_mopd_token_batch")

    cfg = config.validate_cfg(cfg)
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    placement = ModelParallelComponentPlacement(cfg, cluster)
    dp_size = config._agent_actor_dp_size(cfg, placement)
    plan = build_distillation_plan(cfg)
    token_batch = build_token_batch_config(cfg, plan, dp_size)

    assert placement.is_disaggregated and dp_size == 2
    assert cfg.data.rollout_batch_size is None and cfg.data.shuffle
    assert cfg.agentloop.task_name == "envscaler_dapo"
    assert token_batch.target_tokens_by_teacher == {"tooluse": 500_000, "math": 500_000}
    assert token_batch.max_buffered_tokens_by_teacher == {
        "tooluse": 2_500_000,
        "math": 2_500_000,
    }


@pytest.mark.parametrize("token_batch", [True, False])
def test_envscaler_dapo_dataset_filters_or_builds_equal_batches(tmp_path, token_batch):
    from types import SimpleNamespace

    from examples.agent.envscaler.train_mopd import EnvScalerDAPODataset

    environments = tmp_path / "environments.json"
    environments.write_text(
        json.dumps(
            {
                key: {"environment_introduction": prompt, "constraints_rules": []}
                for key, prompt in {
                    "short": "short task",
                    "long": "word " * 100,
                }.items()
            }
        ),
        encoding="utf-8",
    )
    scenarios = tmp_path / "tasks.json"
    scenarios.write_text(
        json.dumps([{"task_id": key, "env_id": key} for key in ("short", "long")]),
        encoding="utf-8",
    )
    math = tmp_path / "math.jsonl"
    math.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": [{"role": "user", "content": f"What is {value} + 1?"}],
                    "reward_model": {"ground_truth": value + 1},
                }
            )
            for value in (1, 2)
        ),
        encoding="utf-8",
    )

    def encode(text):
        return [1] * len(text.split())

    tokenizer = SimpleNamespace(
        is_fast=True,
        eos_token_id=0,
        encode=encode,
        batch_encode_plus=lambda texts: {"input_ids": [encode(text) for text in texts]},
        apply_chat_template=lambda messages, **kwargs: " ".join(
            message["content"] for message in messages
        ),
    )
    cfg = OmegaConf.create(
        {
            "data": {
                "environment_path": str(environments),
                "train_data_paths": [str(scenarios)],
                "math_data_path": str(math),
                "max_prompt_length": 64 if token_batch else 128,
                "apply_chat_template": False,
                "filter_prompt_by_length": True,
                "prompt_key": "prompt",
                "answer_key": "answer",
                "rollout_batch_size": None if token_batch else 4,
                "shuffle": False,
                "seed": 1,
            },
            "distillation": {"enabled": True},
            "runner": {"max_steps": 1},
            "rollout_buffer": {"token_batch": {"enabled": token_batch}},
        }
    )

    dataset = EnvScalerDAPODataset(cfg, tokenizer)
    rows = [dataset[idx] for idx in range(len(dataset))]
    assert sorted(row.answer for row in rows if row.meta["data_source"] == "math") == [
        ["2"],
        ["3"],
    ]
    assert sorted(
        row.answer["task_id"] for row in rows if row.meta["data_source"] == "tooluse"
    ) == (["short"] if token_batch else ["long", "short"])


if __name__ == "__main__":
    unittest.main()
