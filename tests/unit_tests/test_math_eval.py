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
import csv
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from examples.reasoning.eval_math import (
    _decode_math_response,
    _evaluate,
    _evaluation_fingerprints,
    _grade,
    _has_boxed_answer,
    _load_questions,
    _resolved_dp_size,
    _rollout_layout,
    _score,
    _write_summary,
    main,
)
from rlinf.data.datasets.reasoning.math_prompt import format_dapo_math_prompt


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (r"First guess: \boxed{9}. Final answer: \boxed{007}.", True),
        (r"First guess: \boxed{7}. Final answer: \boxed{9}.", False),
        (r"\boxed{7.5}", False),
        ("7", False),
        ("", False),
    ],
)
def test_aime_scores_final_boxed_integer(response, expected):
    assert _score(response, "7", "AIME2025") is expected


def test_math500_scores_equivalent_latex():
    pytest.importorskip("math_verify")
    assert _grade(r"Answer: \boxed{\frac{3}{6}}", r"\frac{1}{2}", "MATH-500") == (
        True,
        True,
    )
    assert not _score(r"\boxed{9}", "7", "MATH-500")


def test_math500_missing_dependency_fails_before_engine(monkeypatch):
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    monkeypatch.setitem(sys.modules, "math_verify", None)
    monkeypatch.setitem(
        sys.modules,
        "sglang",
        SimpleNamespace(Engine=lambda **_: pytest.fail("Engine was created")),
    )
    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning_eval", "max_steps": -1},
            "rollout": {"rollout_backend": "sglang"},
            "algorithm": {"group_size": 1},
            "data": {"dataset_name": "MATH-500", "val_rollout_batch_size": None},
        }
    )
    with pytest.raises(ImportError, match="uv pip install math-verify"):
        main.__wrapped__(cfg)
    with pytest.raises(ImportError, match="uv pip install math-verify"):
        asyncio.run(_evaluate(None, None, cfg, [], {}, None, 1, {}))
    assert _score(r"\boxed{7}", "7", "AIME2026")
    assert _grade("Answer: -1", "-1", "DAPO-17K") == (True, True)


def test_boxed_math_prompt_preserves_the_problem():
    problem = "Consider these cases.\n\nFind all solutions."
    legacy = (
        "Solve the following math problem step by step. "
        "The last line of your response should be of the form Answer: $Answer.\n\n"
        + problem
        + '\n\nRemember to put your answer on its own line after "Answer:".'
    )
    prompt = format_dapo_math_prompt(problem)
    assert format_dapo_math_prompt(legacy) == format_dapo_math_prompt(prompt) == prompt
    assert prompt.count(r"Answer: \boxed{...}") == 1
    assert prompt.split("\n\n")[1:-1] == problem.split("\n\n")


def test_dapo_uses_final_answer_line_and_signed_integers():
    assert _grade("Answer: 4\nAnswer: $-12345$", "-12345", "DAPO-17K") == (True, True)
    assert _grade(r"Answer: \boxed{-12345}", "-12345", "DAPO-17K") == (True, True)
    assert _grade(r"Answer: \boxed{42}", "41", "DAPO-17K") == (False, True)
    assert _grade("Answer: 3.5", "3", "DAPO-17K") == (False, False)


def test_math_final_answer_format():
    assert _has_boxed_answer(r"\boxed{\frac{3}{6}}")
    assert _has_boxed_answer(r"\boxed{\{1,2\}}")
    assert not _has_boxed_answer(r"\boxed{ }")
    assert not _has_boxed_answer(r"\boxed{2} then \boxed{3")


@pytest.fixture
def grouped_evaluation(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from omegaconf import OmegaConf
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    path = tmp_path / "AIME2026" / "data"
    path.mkdir(parents=True)
    pq.write_table(
        pa.table({"problem": ["A", "B", "C"], "answer": [1, 2, 3]}),
        path / "test.parquet",
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"?": 0, r"\boxed{2}": 1, r"\boxed{3}": 2}, unk_token="?")
        ),
        unk_token="?",
        additional_special_tokens=["</think>"],
        chat_template="{{ messages[0].content }}",
    )

    # Each call represents the four draws for one question, including the tail batch.
    expected_calls = iter([(0, [1, 1, 1, 1]), (1, [1, 2, 2, 2]), (0, [2, 2, 2, 2])])

    class Engine:
        async def async_generate(self, *, input_ids, sampling_params, routed_dp_rank):
            rank, answers = next(expected_calls)
            assert routed_dp_rank == rank
            assert len(input_ids) == len(answers)
            return [
                {
                    "output_ids": [0] * i + [answer],
                    "meta_info": {
                        "completion_tokens": i + 1,
                        "finish_reason": {"type": "length" if i == 3 else "stop"},
                    },
                }
                for i, answer in enumerate(answers)
            ]

    checkpoint = tmp_path / "hf"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    config_dir = Path(__file__).resolve().parents[2] / "examples/reasoning/config/math"
    cfg = OmegaConf.load(config_dir / "eval_qwen3.5-2b.yaml")
    cfg.data.dataset_name = "AIME2026"
    cfg.data.val_data_paths = [str(path / "test.parquet")]
    cfg.data.val_rollout_batch_size = 2
    cfg.data.prompt_suffix = ""
    cfg.data.apply_chat_template_kwargs = {}
    cfg.runner.experiment_name = "base"
    cfg.runner.output_dir = str(tmp_path)
    cfg.rollout.model.model_path = str(checkpoint.resolve())
    OmegaConf.set_struct(cfg, True)
    output = tmp_path / "base" / "AIME2026.jsonl"
    output.parent.mkdir()
    monkeypatch.setattr(
        "rlinf.models.tokenization.hf.hf_tokenizer", lambda *args, **kwargs: tokenizer
    )
    umask = os.umask(0o022)
    try:
        metrics = asyncio.run(
            _evaluate(
                Engine(),
                tokenizer,
                cfg,
                _load_questions(cfg.data),
                {},
                output,
                dp_size=2,
                fingerprints=_evaluation_fingerprints(
                    cfg, cfg.rollout.model.model_path, _resolved_dp_size(cfg, 0)
                ),
            )
        )
    finally:
        os.umask(umask)
    return cfg, output, metrics


def test_grouped_eval_keeps_tail_and_scores_per_question(tmp_path, grouped_evaluation):
    cfg, output, metrics = grouped_evaluation
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [sum(sample["correct"] for sample in row["samples"]) for row in records] == [
        0,
        1,
        4,
    ]
    assert metrics["pass@1"] == pytest.approx(5 / 12)
    assert metrics["pass@4"] == pytest.approx(2 / 3)
    assert metrics["first_sample_accuracy"] == pytest.approx(2 / 3)
    assert metrics["total_num_trajectories"] == 12
    assert metrics["avg_prompt_length"] == 1
    assert metrics["avg_response_length"] == 2.5
    assert metrics["avg_total_length"] == 3.5
    assert metrics["total_response_tokens"] == 30
    assert metrics["final_answer_format"] == 1
    assert metrics["length_limit_rate"] == 0.25
    assert records[-1]["prompt_tokens"] == 1
    assert [s["response_tokens"] for s in records[-1]["samples"]] == [1, 2, 3, 4]

    summaries = [{"model": model, **metrics} for model in ("base", "step160")]
    for row in summaries:
        _write_summary(tmp_path, row)
    assert json.loads((tmp_path / "summary.json").read_text()) == summaries
    with (tmp_path / "summary.csv").open() as stream:
        assert [row["model"] for row in csv.DictReader(stream)] == ["base", "step160"]

    for missing in (("json", "csv"), ("csv",), ("json",)):
        for summary in summaries:
            _write_summary(tmp_path, summary)
        for suffix in missing:
            file = tmp_path / f"summary.{suffix}"
            if len(missing) == 2:
                file.unlink()
            elif suffix == "json":
                file.write_text(json.dumps(summaries[1:]), encoding="utf-8")
            else:
                header, *remaining = file.read_text().splitlines()
                step160 = next(row for row in remaining if row.startswith("step160,"))
                file.write_text(header + "\n" + step160 + "\n", encoding="utf-8")
        main.__wrapped__(cfg)
        reported = json.loads((tmp_path / "summary.json").read_text())
        assert reported.count(summaries[0]) == 1
        if len(missing) == 1:
            assert reported.count(summaries[1]) == 1
        with (tmp_path / "summary.csv").open() as stream:
            assert [row["model"] for row in csv.DictReader(stream)].count("base") == 1
        with pytest.raises(FileExistsError):
            main.__wrapped__(cfg)
    (tmp_path / "summary.json").unlink()
    truncated = (json.dumps(records[0]) + "\n").encode("utf-8")
    output.write_bytes(truncated)
    meta = output.with_suffix(".meta.json")
    published = json.loads(meta.read_text(encoding="utf-8"))
    published["jsonl_sha256"] = hashlib.sha256(truncated).hexdigest()
    meta.write_text(json.dumps(published), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 3 complete questions"):
        main.__wrapped__(cfg)
    assert json.loads(output.read_text()) == records[0]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("checkpoint", None),
        ("algorithm.sampling_params.temperature", 0.5),
        ("data.prompt_suffix", "?"),
        ("data.val_rollout_batch_size", 3),
        ("rollout.tensor_parallel_size", 2),
        ("rollout.pipeline_parallel_size", 2),
        ("cluster.component_placement.rollout", "0-1"),
    ],
)
def test_recovery_rejects_mismatched_fingerprints(
    tmp_path, grouped_evaluation, field, value
):
    from omegaconf import OmegaConf

    cfg, _, _ = grouped_evaluation
    if field == "checkpoint":
        weights = Path(cfg.rollout.model.model_path) / "model.safetensors"
        previous = weights.stat()
        weights.write_bytes(b"updated")
        os.utime(
            weights, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000)
        )
        error = "checkpoint fingerprint mismatch"
    else:
        OmegaConf.update(cfg, field, value)
        error = "evaluation config fingerprint mismatch"
    with pytest.raises(ValueError, match=error):
        main.__wrapped__(cfg)
    assert not (tmp_path / "summary.json").exists()
    assert not (tmp_path / "summary.csv").exists()


def test_recovery_rejects_replaced_jsonl(tmp_path, grouped_evaluation):
    cfg, output, _ = grouped_evaluation
    original = output.read_bytes()
    replacement = original.replace(b'"correct": false', b'"correct": true', 1)
    assert replacement != original
    output.write_bytes(replacement)

    with pytest.raises(ValueError, match="JSONL SHA-256 mismatch"):
        main.__wrapped__(cfg)
    assert not (tmp_path / "summary.json").exists()
    assert not (tmp_path / "summary.csv").exists()


def test_recovery_resolves_hub_snapshot_and_all_gpu_dp_size(
    tmp_path, grouped_evaluation, monkeypatch
):
    from types import SimpleNamespace

    cfg, output, _ = grouped_evaluation
    snap_a = Path(cfg.rollout.model.model_path)
    snap_b = tmp_path / "hf_rev2"
    snap_b.mkdir()
    (snap_b / "config.json").write_text('{"rev": 2}', encoding="utf-8")
    (snap_b / "model.safetensors").write_bytes(b"weights2")

    # Hub repo ID must resolve to an immutable snapshot, rejecting revision drift.
    cfg.rollout.model.model_path = "org/fake-model"
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda _: str(snap_b))
    with pytest.raises(ValueError, match="checkpoint fingerprint mismatch"):
        main.__wrapped__(cfg)

    # rollout=all (case-insensitive) must fingerprint the resolved replica count (dp_size).
    cfg.rollout.model.model_path = str(snap_a)
    cfg.cluster.component_placement.rollout = "ALL"
    meta = output.with_suffix(".meta.json")
    published = json.loads(meta.read_text(encoding="utf-8"))
    published.update(_evaluation_fingerprints(cfg, str(snap_a), dp_size=4))
    meta.write_text(json.dumps(published), encoding="utf-8")

    monkeypatch.setattr(
        "examples.reasoning.eval_math.Worker.torch_platform",
        SimpleNamespace(device_count=lambda: 2),
    )
    with pytest.raises(ValueError, match="evaluation config fingerprint mismatch"):
        main.__wrapped__(cfg)


def test_recovery_requires_opt_in_for_legacy_jsonl(tmp_path, grouped_evaluation):
    from omegaconf import OmegaConf

    cfg, output, metrics = grouped_evaluation
    output.with_suffix(".meta.json").unlink()
    with pytest.raises(ValueError, match="missing metadata"):
        main.__wrapped__(cfg)
    assert not (tmp_path / "summary.json").exists()
    assert not (tmp_path / "summary.csv").exists()

    OmegaConf.update(cfg, "runner.allow_legacy_recovery", True, force_add=True)
    main.__wrapped__(cfg)
    assert json.loads((tmp_path / "summary.json").read_text()) == [
        {"model": "base", **metrics}
    ]


def test_publish_uses_umask_and_preserves_summary_mode(
    tmp_path, grouped_evaluation, monkeypatch
):
    _, output, metrics = grouped_evaluation
    summary_json = tmp_path / "summary.json"
    summary_csv = tmp_path / "summary.csv"
    summary = {"model": "base", **metrics}
    umask = os.umask(0o022)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                os, "umask", lambda _: pytest.fail("Unexpected os.umask call")
            )
            _write_summary(tmp_path, summary)
        for file in (
            output,
            output.with_suffix(".meta.json"),
            summary_json,
            summary_csv,
        ):
            assert stat.S_IMODE(file.stat().st_mode) == 0o644

        for file in (summary_json, summary_csv):
            file.chmod(0o640)
        _write_summary(tmp_path, summary)
        for file in (summary_json, summary_csv):
            assert stat.S_IMODE(file.stat().st_mode) == 0o640
    finally:
        os.umask(umask)


def test_jsonl_publish_cleans_up_and_never_overwrites(tmp_path, monkeypatch):
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "data": {
                "dataset_name": "AIME2026",
                "prompt_key": "problem",
                "answer_key": "answer",
                "val_rollout_batch_size": 1,
                "apply_chat_template": False,
                "prompt_suffix": "",
                "max_prompt_length": 16,
            },
            "algorithm": {"group_size": 1},
            "runner": {"max_steps": -1, "output_dir": str(tmp_path)},
            "rollout": {"print_outputs": False},
        }
    )

    class Tokenizer:
        def encode(self, _):
            return [1]

        def decode(self, ids, **kwargs):
            return r"\boxed{7}"

        def convert_tokens_to_ids(self, _):
            return None

    async def run():
        gate = asyncio.Event()
        waiting = 0

        class Engine:
            async def async_generate(
                self, *, input_ids, sampling_params, routed_dp_rank
            ):
                nonlocal waiting
                waiting += 1
                if waiting == 2:
                    gate.set()
                await gate.wait()
                return [
                    {
                        "output_ids": [2],
                        "meta_info": {
                            "completion_tokens": 1,
                            "finish_reason": {"type": self.finish},
                        },
                    }
                    for _ in input_ids
                ]

        engine = Engine()
        output_dir = tmp_path / "model"
        output_dir.mkdir()
        result = output_dir / "scores.jsonl"
        meta = result.with_suffix(".meta.json")
        rows = [{"problem": "A", "answer": 7}, {"problem": "B", "answer": 7}]

        def fingerprints(label):
            return {"checkpoint_fingerprint": label, "eval_config_fingerprint": label}

        async def evaluate(label="first"):
            return await _evaluate(
                engine, Tokenizer(), cfg, rows, {}, result, 1, fingerprints(label)
            )

        gate.set()
        engine.finish = "abort"
        with pytest.raises(RuntimeError, match="aborted"):
            await evaluate()
        assert not list(output_dir.iterdir())

        engine.finish = "stop"
        with monkeypatch.context() as patch:

            def reject_link(*_):
                raise OSError("hard links unavailable")

            patch.setattr("examples.reasoning.eval_math.os.link", reject_link)
            with pytest.raises(OSError, match="hard links unavailable"):
                await evaluate()
        assert not list(output_dir.iterdir())

        waiting = 0
        gate.clear()
        results = await asyncio.gather(
            evaluate("first"), evaluate("second"), return_exceptions=True
        )
        assert sum(isinstance(value, FileExistsError) for value in results) == 1
        ((winner, metrics),) = [
            (label, value)
            for label, value in zip(("first", "second"), results, strict=True)
            if isinstance(value, dict)
        ]
        assert metrics["questions"] == 2
        assert json.loads(meta.read_text()) == {
            **fingerprints(winner),
            "jsonl_sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
        }
        assert [
            json.loads(line)["index"] for line in result.read_text().splitlines()
        ] == [0, 1]
        assert set(output_dir.iterdir()) == {result, meta}
        original = result.read_bytes()
        with pytest.raises(FileExistsError):
            await evaluate()
        assert result.read_bytes() == original

    asyncio.run(run())


def test_math_eval_presets_match_opd_rollout():
    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).resolve().parents[2] / "examples/reasoning/config/math"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        training = compose(config_name="qwen3.5-2b-opd-k1-pg-fsdp2-sglang")
        for config, dataset, batch_size in [
            ("eval_qwen3.5-2b", "AIME2025", 30),
            ("eval_qwen3.5-2b-aime2026", "AIME2026", 30),
            ("eval_qwen3.5-2b-math500", "MATH-500", 100),
        ]:
            evaluation = compose(config_name=config)
            assert evaluation.rollout.tensor_parallel_size == 1
            assert _rollout_layout(evaluation, device_count=8) == (0, 4)
            assert evaluation.data.dataset_name == dataset
            assert evaluation.data.val_rollout_batch_size == batch_size
            assert evaluation.algorithm.group_size == 4
            assert evaluation.runner.seq_length == training.runner.seq_length
            assert evaluation.data.max_prompt_length == training.data.max_prompt_length
            assert evaluation.rollout.max_model_len == training.rollout.max_model_len
            for key in (
                "do_sample",
                "temperature",
                "top_k",
                "top_p",
                "repetition_penalty",
                "max_new_tokens",
            ):
                assert (
                    evaluation.algorithm.sampling_params[key]
                    == training.algorithm.sampling_params[key]
                )


def test_math_eval_groups_gpus_by_tp():
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "cluster": {"num_nodes": 1, "component_placement": {"rollout": "2-5"}},
            "rollout": {"tensor_parallel_size": 2, "pipeline_parallel_size": 1},
        }
    )
    assert _rollout_layout(cfg, 8) == (2, 2)
    cfg.rollout.pipeline_parallel_size = 2
    assert _rollout_layout(cfg, 8) == (2, 1)
    cfg.rollout.tensor_parallel_size = 3
    with pytest.raises(ValueError, match="TP=3, PP=2"):
        _rollout_layout(cfg, 8)


def test_decode_math_response_ignores_unk_and_uses_rightmost_think_tag():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    # Tokenizer without </think> maps it to unk_token_id; <unk> in output must not split.
    no_think_tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"<unk>": 0, "draft": 1, r"\boxed{7}": 2}, unk_token="<unk>")
        ),
        unk_token="<unk>",
    )
    assert no_think_tok.convert_tokens_to_ids("</think>") == no_think_tok.unk_token_id
    response, final_thinking = _decode_math_response(no_think_tok, [1, 0, 2], True)
    _, final_direct = _decode_math_response(no_think_tok, [1, 0, 2], False)
    assert final_thinking == ""
    assert final_direct == response

    # Multiple </think> tags split on the rightmost tag.
    think_tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                {"<unk>": 0, "reason": 1, r"\boxed{1}": 2, r"\boxed{42}": 3},
                unk_token="<unk>",
            )
        ),
        unk_token="<unk>",
        additional_special_tokens=["</think>"],
    )
    end_id = think_tok.convert_tokens_to_ids("</think>")
    _, final = _decode_math_response(think_tok, [1, end_id, 2, end_id, 3], True)
    assert final.strip() == r"\boxed{42}"
