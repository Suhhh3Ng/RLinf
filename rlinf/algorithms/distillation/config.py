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

"""Static configuration and derived requirements for language distillation."""

import math
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping

ALIASES = {"kl": "k1", "mse": "k2", "low_var_kl": "k3"}
SAMPLED_MODES = frozenset({"k1", "k2", "k3", "abs"})
DISTRIBUTION_MODES = frozenset(
    {
        "forward_kl_topk",
        "forward_kl_topk_tail",
        "reverse_kl_topk",
        "reverse_kl_topk_tail",
    }
)


@dataclass(frozen=True)
class DistillationLossConfig:
    """Loss parameters; aliases are resolved without changing user configuration."""

    loss_mode: str = "k3"
    use_policy_gradient: bool = True
    use_task_rewards: bool = False
    distillation_loss_coef: float = 1.0
    topk: int = 64
    topk_source: str = "teacher"
    mc_k: int = 1
    policy_loss_mode: str = "vanilla"
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.28
    clip_ratio_c: float = 3.0
    loss_max_clamp: float | None = None
    log_prob_min_clamp: float | None = None
    tail_mass_eps: float = 1e-6

    @property
    def canonical_loss_mode(self) -> str:
        """Return the registered name for this loss."""
        return ALIASES.get(self.loss_mode, self.loss_mode)

    def __post_init__(self) -> None:
        mode = self.canonical_loss_mode
        if mode not in SAMPLED_MODES | DISTRIBUTION_MODES:
            raise ValueError(f"Unknown distillation loss_mode: {self.loss_mode!r}")
        if type(self.mc_k) is not int or self.mc_k < 1:
            raise ValueError(f"Expected a positive integer mc_k, got {self.mc_k!r}")
        if self.mc_k > 1 and (
            mode not in SAMPLED_MODES or not self.use_policy_gradient
        ):
            raise ValueError(
                "mc_k > 1 requires a sampled-token loss with use_policy_gradient=True"
            )
        if mode == "k1" and not self.use_policy_gradient:
            raise ValueError("k1/kl requires use_policy_gradient=True")
        if self.policy_loss_mode != "vanilla":
            raise ValueError("Distillation requires policy_loss_mode='vanilla'")
        if self.topk_source not in {"teacher", "student"}:
            raise ValueError(
                f"Expected teacher/student topk_source, got {self.topk_source!r}"
            )
        if mode in DISTRIBUTION_MODES:
            if self.use_policy_gradient:
                raise ValueError(
                    "Distribution objectives require use_policy_gradient=False"
                )
            if type(self.topk) is not int or (self.topk != -1 and self.topk <= 0):
                raise ValueError(f"Expected positive topk or -1, got {self.topk!r}")
            if (
                mode.startswith("reverse")
                and self.topk != -1
                and self.topk_source != "student"
            ):
                raise ValueError("Finite reverse KL requires topk_source='student'")
            if (
                mode.endswith("_tail") or mode.startswith("reverse") or self.topk == -1
            ) and self.log_prob_min_clamp is not None:
                raise ValueError(
                    "Tail, reverse and full KL require log_prob_min_clamp=None"
                )
        for name in ("clip_ratio_low", "clip_ratio_high", "distillation_loss_coef"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Expected finite nonnegative {name}, got {value}")
        if self.clip_ratio_low > 1:
            raise ValueError("clip_ratio_low must not exceed 1")
        if not math.isfinite(self.clip_ratio_c) or self.clip_ratio_c <= 1:
            raise ValueError("clip_ratio_c must be finite and greater than 1")
        if not 0 < self.tail_mass_eps < 1:
            raise ValueError("tail_mass_eps must be in (0, 1)")
        if self.loss_max_clamp is not None and (
            not math.isfinite(self.loss_max_clamp) or self.loss_max_clamp <= 0
        ):
            raise ValueError("loss_max_clamp must be finite and positive")
        if self.log_prob_min_clamp is not None and (
            not math.isfinite(self.log_prob_min_clamp) or self.log_prob_min_clamp > 0
        ):
            raise ValueError("log_prob_min_clamp must be finite and nonpositive")


@dataclass(frozen=True)
class TeacherModelConfig:
    """Frozen model and inference topology, independent of Student placement."""

    model_path: str
    num_replicas: int = 1
    inference: Mapping = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model_path:
            raise ValueError("Teacher model_path must be nonempty")
        for name, value in (
            ("num_replicas", self.num_replicas),
            ("tensor_parallel_size", self.inference.get("tensor_parallel_size", 1)),
            ("pipeline_parallel_size", self.inference.get("pipeline_parallel_size", 1)),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"Expected positive integer {name}, got {value!r}")
        if self.inference.get("backend", "sglang") not in {"sglang", "vllm"}:
            raise ValueError("Teacher backend must be sglang or vllm")


@dataclass(frozen=True)
class DistillationConfig:
    """Sample-routed distillation configuration."""

    enabled: bool = False
    teacher_key: str = "data_source"
    teacher_models: Mapping[str, TeacherModelConfig] = field(default_factory=dict)
    distillation_loss: DistillationLossConfig = field(
        default_factory=DistillationLossConfig
    )


@dataclass(frozen=True)
class DistillationPlan:
    """Requirements shared by rollout, inference and training workers."""

    enabled: bool = False
    separate_async: bool = False
    mc_k: int = 1
    canonical_loss_mode: str = ""
    topk: int | None = None
    support_source: str = "sampled"
    target_format: str = "sampled"
    scoring_stage: str = "rollout"
    need_rollout_topk: bool = False
    need_current_logprobs: bool = True
    need_old_logprobs: bool = True
    need_task_rewards: bool = True
    need_task_advantages: bool = True
    need_entropy: bool = False
    use_policy_gradient: bool = False
    teacher_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class TokenBatchConfig:
    """Token budgets and admission limits for async distillation."""

    enabled: bool = False
    target_tokens: int = 0
    target_tokens_by_teacher: Mapping[str, int] = field(default_factory=dict)
    max_buffered_tokens_by_teacher: Mapping[str, int] = field(default_factory=dict)
    max_inflight_groups: int = 0
    max_inflight_groups_by_teacher: Mapping[str, int] = field(default_factory=dict)
    initial_tokens_per_group: int = 4096
    ema_alpha: float = 0.1
    inflight_estimate_factor: float = 0.85
    min_tokens_per_group_estimate: int = 256
    min_teacher_ratio_scale: float = 1.0
    rebalance_credit: bool = False
    max_credit_ratio: float = 0.25

    def __post_init__(self) -> None:
        for name in (
            "target_tokens_by_teacher",
            "max_buffered_tokens_by_teacher",
            "max_inflight_groups_by_teacher",
        ):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def is_token_batch_enabled(cfg: Mapping) -> bool:
    """Return whether the rollout buffer releases batches by valid token count."""
    return bool(
        ((cfg.get("rollout_buffer") or {}).get("token_batch") or {}).get(
            "enabled", False
        )
    )


def _teacher_mapping(value: object, keys: tuple[str, ...], name: str) -> Mapping:
    if not isinstance(value, Mapping) or value.keys() != set(keys):
        raise ValueError(
            f"{name} must map exactly the Teacher keys {keys}, found {value!r}."
        )
    return value


def _allocate_teacher_tokens(
    total: int, ratios: Mapping[str, Fraction]
) -> dict[str, int]:
    remaining = dict(ratios)
    minimums = {}
    while True:
        weight = sum(remaining.values())
        quotas = {key: total * ratio / weight for key, ratio in remaining.items()}
        counts = {key: int(quota) for key, quota in quotas.items()}
        remainder_order = sorted(
            quotas, key=lambda key: quotas[key] - counts[key], reverse=True
        )
        for key in remainder_order[: total - sum(counts.values())]:
            counts[key] += 1
        zero_quota_keys = [key for key in counts if counts[key] == 0]
        if not zero_quota_keys:
            return {
                key: minimums[key] if key in minimums else counts[key] for key in ratios
            }
        # Reserve the minimum for zero-quota teachers and reapportion the rest.
        for key in zero_quota_keys:
            minimums[key] = 1
            del remaining[key]
        total -= len(zero_quota_keys)


def build_token_batch_config(
    cfg: Mapping, plan: DistillationPlan, actor_dp_size: int
) -> TokenBatchConfig:
    """Resolve token-batch budgets and limits without changing user configuration.

    Args:
        cfg: Run configuration with the global inflight limit already resolved.
        plan: Distillation requirements and Teacher keys for the run.
        actor_dp_size: Number of actor data-parallel ranks.

    Returns:
        Validated token-batch settings, or disabled defaults.

    Raises:
        ValueError: The enabled mode has incompatible settings or invalid limits.
    """
    if not is_token_batch_enabled(cfg):
        return TokenBatchConfig()

    algorithm = cfg.get("algorithm", {})
    runner = cfg.get("runner", {})
    buffer = cfg["rollout_buffer"]
    section = buffer["token_batch"]
    for name, expected, actual in (
        ("distillation.enabled", True, plan.enabled),
        (
            "runner.execution_mode",
            "separate_async",
            "separate_async" if plan.separate_async else "sync",
        ),
        ("distillation_loss.use_task_rewards", False, plan.need_task_rewards),
        ("algorithm.group_size", 1, algorithm.get("group_size")),
        ("algorithm.loss_agg_func", "token-mean", algorithm.get("loss_agg_func")),
        (
            "session_server.enable",
            False,
            (cfg.get("session_server") or {}).get("enable", False),
        ),
    ):
        if actual != expected:
            raise ValueError(
                f"Token batching requires {name}={expected!r}, found {actual!r}."
            )
    n_minibatches = algorithm.get("n_minibatches")
    if type(n_minibatches) is not int or n_minibatches != 1:
        raise ValueError(
            f"Token batching requires algorithm.n_minibatches=1, found {n_minibatches!r}."
        )
    use_valid_token_scale = algorithm.get("use_valid_token_scale", False)
    if use_valid_token_scale is not False:
        raise ValueError(
            "Token batching requires algorithm.use_valid_token_scale=False, "
            f"found {use_valid_token_scale!r}."
        )
    loss_scales = algorithm.get("loss_scales", [])
    if loss_scales:
        raise ValueError(
            f"Token batching requires empty algorithm.loss_scales, found {loss_scales!r}."
        )
    max_steps = runner.get("max_steps", -1)
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError(
            f"Token batching requires an integer runner.max_steps >= 1, found {max_steps!r}."
        )

    keys = plan.teacher_keys
    if not keys:
        raise ValueError(
            f"Token batching requires at least one Teacher key, found {keys!r}."
        )
    if type(actor_dp_size) is not int or actor_dp_size < 1:
        raise ValueError(
            f"Actor data-parallel size must be an integer >= 1, found {actor_dp_size!r}."
        )
    target = section.get("target_tokens")
    if type(target) is not int or target < max(actor_dp_size, len(keys)):
        raise ValueError(
            "rollout_buffer.token_batch.target_tokens must be an integer at least as "
            f"large as the actor data-parallel size ({actor_dp_size}) and the number "
            f"of Teachers ({len(keys)}), found {target!r}."
        )
    raw_ratios = section.get("teacher_ratios")
    weights = dict.fromkeys(keys, Fraction(1))
    if raw_ratios is not None:
        ratios = _teacher_mapping(raw_ratios, keys, "token_batch.teacher_ratios")
        for key in keys:
            ratio = ratios[key]
            if (
                isinstance(ratio, bool)
                or not isinstance(ratio, (int, float))
                or ratio <= 0
                or (isinstance(ratio, float) and not math.isfinite(ratio))
            ):
                raise ValueError(
                    f"token_batch.teacher_ratios[{key!r}] must be a finite positive number, found {ratio!r}."
                )
            weights[key] = (
                Fraction(str(ratio)) if isinstance(ratio, float) else Fraction(ratio)
            )
    targets = _allocate_teacher_tokens(target, weights)

    global_limit = buffer.get("max_inflight_groups")
    if type(global_limit) is not int or global_limit < 1:
        raise ValueError(
            f"rollout_buffer.max_inflight_groups must be an integer >= 1, found {global_limit!r}."
        )
    inflight_limits = section.get("max_inflight_groups")
    if inflight_limits is None:
        inflight_limits = dict.fromkeys(keys, global_limit)
    else:
        inflight_limits = _teacher_mapping(
            inflight_limits, keys, "token_batch.max_inflight_groups"
        )
    for key, limit in inflight_limits.items():
        if type(limit) is not int or not 1 <= limit <= global_limit:
            raise ValueError(
                f"token_batch.max_inflight_groups[{key!r}] must be an integer in [1, {global_limit}], found {limit!r}."
            )

    threshold = algorithm.get("staleness_threshold")
    if threshold is not None and (type(threshold) is not int or threshold < 0):
        raise ValueError(
            f"algorithm.staleness_threshold must be a nonnegative integer or None, found {threshold!r}."
        )
    depth = 2 if threshold is None else threshold + 1
    default_capacity = {key: depth * count for key, count in targets.items()}
    capacity = section.get("max_buffered_tokens")
    if capacity is None:
        capacity = default_capacity
    elif type(capacity) is int:
        capacity = dict.fromkeys(keys, capacity)
    else:
        capacity = _teacher_mapping(capacity, keys, "token_batch.max_buffered_tokens")
    for key, limit in capacity.items():
        if type(limit) is not int or limit < targets[key]:
            raise ValueError(
                f"token_batch.max_buffered_tokens[{key!r}] must be an integer >= {targets[key]}, found {limit!r}."
            )
        if threshold is not None and limit != default_capacity[key]:
            raise ValueError(
                f"token_batch.max_buffered_tokens[{key!r}] must equal "
                f"(staleness_threshold + 1) * target_tokens_by_teacher[{key!r}] "
                f"({default_capacity[key]}), found {limit!r}."
            )

    minimum = section.get("min_tokens_per_group_estimate", 256)
    if type(minimum) is not int or minimum < 1:
        raise ValueError(
            f"token_batch.min_tokens_per_group_estimate must be an integer >= 1, found {minimum!r}."
        )
    initial = section.get("initial_tokens_per_group", 4096)
    if type(initial) is not int or initial < minimum:
        raise ValueError(
            f"token_batch.initial_tokens_per_group must be an integer >= {minimum}, found {initial!r}."
        )
    rebalance_credit = section.get("rebalance_credit", False)
    if type(rebalance_credit) is not bool:
        raise ValueError(
            f"token_batch.rebalance_credit must be a bool, found {rebalance_credit!r}."
        )
    parameters = {}
    for name, default, upper in (
        ("ema_alpha", 0.1, 1.0),
        ("inflight_estimate_factor", 0.85, 1.0),
        ("min_teacher_ratio_scale", 1.0, 1.0),
        ("max_credit_ratio", 0.25, 0.5),
    ):
        value = section.get(name, default)
        allow_zero = name == "max_credit_ratio"
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= upper
            or (value == 0 and not allow_zero)
        ):
            interval = f"{'[' if allow_zero else '('}0, {upper}]"
            raise ValueError(
                f"token_batch.{name} must be a finite number in {interval}, found {value!r}."
            )
        parameters[name] = float(value)
    return TokenBatchConfig(
        enabled=True,
        target_tokens=target,
        target_tokens_by_teacher=targets,
        max_buffered_tokens_by_teacher=capacity,
        max_inflight_groups=global_limit,
        max_inflight_groups_by_teacher=inflight_limits,
        initial_tokens_per_group=initial,
        min_tokens_per_group_estimate=minimum,
        rebalance_credit=rebalance_credit,
        **parameters,
    )


def validate_pg_sampling(sampling: Mapping) -> None:
    """Require unmodified categorical probabilities for Student policy gradients."""
    if (
        not sampling.get("do_sample", True)
        or sampling.get("temperature", 1.0) != 1.0
        or sampling.get("top_p", 1.0) != 1.0
        or sampling.get("top_k", -1) not in (-1, 0)
        or sampling.get("repetition_penalty", 1.0) != 1.0
        or sampling.get("min_new_tokens", 0) != 0
        or sampling.get("min_p", 0.0) != 0.0
        or sampling.get("frequency_penalty", 0.0) != 0.0
        or sampling.get("presence_penalty", 0.0) != 0.0
        or any(
            sampling.get(key)
            for key in ("logit_bias", "json_schema", "regex", "ebnf", "structural_tag")
        )
    ):
        raise ValueError(
            "Distillation PG requires do_sample=True, temperature=1, top_p=1, "
            "disabled sampling top_k, min_new_tokens=0 and unmodified model probabilities"
        )


def build_distillation_plan(cfg: Mapping) -> DistillationPlan:
    """Derive data dependencies without mutating the Hydra configuration."""
    section = cfg.get("distillation")
    if not section or not section.get("enabled", False):
        return DistillationPlan()
    if (cfg.get("session_server") or {}).get("enable", False):
        raise ValueError(
            "Distillation requires session_server.enable=False so trajectories are scored before buffering"
        )
    runner = cfg.get("runner", {})
    execution_mode = runner.get(
        "execution_mode", "separate_async" if runner.get("async_mode") else "sync"
    )
    if execution_mode not in {"sync", "separate_async"}:
        raise ValueError(
            f"Expected sync or separate_async for distillation, got {execution_mode!r}"
        )
    separate = execution_mode == "separate_async"
    if "async_mode" in runner and runner["async_mode"] != separate:
        raise ValueError("runner.async_mode disagrees with runner.execution_mode")
    teachers = section.get("teacher_models", {})
    if not teachers or any(
        not isinstance(key, str) or not key.strip() for key in teachers
    ):
        raise ValueError(
            "Expected at least one Teacher model with a nonempty string key"
        )
    route_field = section.get("teacher_key", "data_source")
    if not isinstance(route_field, str) or not route_field.strip():
        raise ValueError("Expected a nonempty distillation.teacher_key")
    for model in teachers.values():
        TeacherModelConfig(**model)
    loss = DistillationLossConfig(**section.get("distillation_loss", {}))
    mode = loss.canonical_loss_mode
    distribution = mode in DISTRIBUTION_MODES
    source = (
        ("full" if loss.topk == -1 else loss.topk_source) if distribution else "sampled"
    )
    algorithm = cfg.get("algorithm", {})
    if separate and source == "student":
        raise ValueError("Student top-k is supported only for synchronous distillation")
    if (separate or loss.mc_k > 1) and algorithm.get("importance_sampling_fix", False):
        raise ValueError(
            "Async OPD and MC-K use rollout behavior logprobs directly; disable importance_sampling_fix"
        )
    if separate:
        if (
            algorithm.get("recompute_logprobs", False)
            or algorithm.get("kl_beta", 0)
            or algorithm.get("reinpp_kl_beta", 0)
        ):
            raise ValueError(
                "separate_async requires rollout behavior logprobs and does not run reference inference"
            )
        if cfg.get("critic", {}).get("use_critic_model", False):
            raise ValueError("separate_async distillation does not support a critic")
        if runner.get("val_check_interval", -1) > 0:
            raise ValueError(
                "Use a separate evaluation run for separate_async distillation"
            )
    if (separate or loss.mc_k > 1) and cfg.get("rollout", {}).get(
        "rollout_backend", "sglang"
    ) != "sglang":
        raise ValueError("separate_async and MC-K require SGLang Student rollout")
    if cfg.get("cluster", {}).get("auto_scheduler", False):
        raise ValueError(
            "Distillation requires fixed placement, not the migration scheduler"
        )
    if loss.use_policy_gradient:
        rollout = cfg.get("rollout", {})
        actor_sampling = algorithm.get("sampling_params") or {}
        sampling = (
            rollout.get("sampling_params")
            if rollout.get("rollout_backend", "sglang") == "sglang"
            else None
        )
        if sampling is None:
            sampling = actor_sampling
        validate_pg_sampling(sampling)
        actor_temperature = actor_sampling.get("temperature")
        if actor_temperature != 1.0:
            raise ValueError(
                "Distillation PG requires algorithm.sampling_params.temperature=1 "
                f"for Actor logprobs, found {actor_temperature}."
            )
    if cfg.get("data", {}).get("type") in {"vlm", "vision_language"}:
        raise ValueError("Distillation supports text-only inputs")
    need_ref = algorithm.get("kl_beta", 0) > 0
    target_format = "mc" if loss.mc_k > 1 else "sampled"
    if distribution:
        target_format = "full" if source == "full" else "sparse"
    return DistillationPlan(
        enabled=True,
        separate_async=separate,
        mc_k=loss.mc_k,
        teacher_keys=tuple(sorted(teachers)),
        canonical_loss_mode=mode,
        topk=loss.topk if distribution else None,
        support_source=source,
        target_format=target_format,
        scoring_stage="rollout",
        need_rollout_topk=source == "student",
        need_current_logprobs=not distribution or loss.use_task_rewards or need_ref,
        need_old_logprobs=loss.use_policy_gradient or loss.use_task_rewards,
        need_task_rewards=loss.use_task_rewards,
        need_task_advantages=loss.use_task_rewards,
        need_entropy=algorithm.get("entropy_bonus", 0) != 0
        or algorithm.get("calculate_entropy", False),
        use_policy_gradient=loss.use_policy_gradient,
    )


def validate_distillation_cfg(cfg: Mapping) -> DistillationPlan:
    """Validate static distillation settings and return their requirements."""
    return build_distillation_plan(cfg)
