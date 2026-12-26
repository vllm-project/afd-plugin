# SPDX-License-Identifier: Apache-2.0
"""Unit tests for afd_plugin.execution_plan.

Pure CPU tests: no torch_npu / NPU required. Parallel/AFD configs are
stubbed with ``types.SimpleNamespace``.
"""

from types import SimpleNamespace

import pytest

from afd_plugin.execution_plan import (
    BatchPartition,
    ExecutionBackend,
    ExecutionPlan,
    SchedulingPolicy,
    resolve_execution_plan,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_plan(partition, policy, backend, num_ubatches):
    plan = ExecutionPlan(
        batch_partition=partition,
        scheduling_policy=policy,
        execution_backend=backend,
        num_ubatches=num_ubatches,
    )
    plan.validate()
    return plan


def _vllm_config(**overrides):
    base = dict(
        enable_dbo=False,
        use_ubatching=False,
        ubatch_size=None,
        enforce_eager=True,
    )
    base.update(overrides)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_dbo=base["enable_dbo"],
            use_ubatching=base["use_ubatching"],
            ubatch_size=base["ubatch_size"],
        ),
        model_config=SimpleNamespace(enforce_eager=base["enforce_eager"]),
    )


# Backwards-compatible alias used by the resolve tests.
_parallel_config = _vllm_config


def _afd_config(execution_plan=None):
    return SimpleNamespace(execution_plan=execution_plan)


# ---------------------------------------------------------------------------
# Valid combinations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "partition,policy,backend,num_ubatches,expected",
    [
        pytest.param(
            BatchPartition.WHOLE_BATCH,
            SchedulingPolicy.SERIAL,
            ExecutionBackend.EAGER,
            1,
            dict(uses_microbatch=False, uses_dbo=False,
                 uses_serial_microbatch=False, uses_graph=False),
            id="whole-serial-eager",
        ),
        pytest.param(
            BatchPartition.WHOLE_BATCH,
            SchedulingPolicy.SERIAL,
            ExecutionBackend.GRAPH,
            1,
            dict(uses_microbatch=False, uses_dbo=False,
                 uses_serial_microbatch=False, uses_graph=True),
            id="whole-serial-graph",
        ),
        pytest.param(
            BatchPartition.MICROBATCH,
            SchedulingPolicy.SERIAL,
            ExecutionBackend.EAGER,
            2,
            dict(uses_microbatch=True, uses_dbo=False,
                 uses_serial_microbatch=True, uses_graph=False),
            id="micro-serial-eager-2",
        ),
        pytest.param(
            BatchPartition.MICROBATCH,
            SchedulingPolicy.SERIAL,
            ExecutionBackend.GRAPH,
            2,
            dict(uses_microbatch=True, uses_dbo=False,
                 uses_serial_microbatch=True, uses_graph=True),
            id="micro-serial-graph-2",
        ),
        pytest.param(
            BatchPartition.MICROBATCH,
            SchedulingPolicy.DBO,
            ExecutionBackend.EAGER,
            2,
            dict(uses_microbatch=True, uses_dbo=True,
                 uses_serial_microbatch=False, uses_graph=False),
            id="micro-dbo-eager-2",
        ),
        pytest.param(
            BatchPartition.MICROBATCH,
            SchedulingPolicy.DBO,
            ExecutionBackend.GRAPH,
            2,
            dict(uses_microbatch=True, uses_dbo=True,
                 uses_serial_microbatch=False, uses_graph=True),
            id="micro-dbo-graph-2",
        ),
        pytest.param(
            BatchPartition.MICROBATCH,
            SchedulingPolicy.SERIAL,
            ExecutionBackend.EAGER,
            3,
            dict(uses_microbatch=True, uses_dbo=False,
                 uses_serial_microbatch=True, uses_graph=False),
            id="micro-serial-eager-3",
        ),
    ],
)
def test_valid_combinations(partition, policy, backend, num_ubatches, expected):
    plan = _make_plan(partition, policy, backend, num_ubatches)
    assert plan.batch_partition == partition
    assert plan.scheduling_policy == policy
    assert plan.execution_backend == backend
    assert plan.num_ubatches == num_ubatches
    assert plan.uses_microbatch is expected["uses_microbatch"]
    assert plan.uses_dbo is expected["uses_dbo"]
    assert plan.uses_serial_microbatch is expected["uses_serial_microbatch"]
    assert plan.uses_graph is expected["uses_graph"]


# ---------------------------------------------------------------------------
# Invalid combinations
# ---------------------------------------------------------------------------


def test_whole_batch_with_dbo_invalid():
    with pytest.raises(ValueError):
        _make_plan(BatchPartition.WHOLE_BATCH, SchedulingPolicy.DBO,
                   ExecutionBackend.EAGER, 1)


def test_whole_batch_with_num_ubatches_2_invalid():
    with pytest.raises(ValueError):
        _make_plan(BatchPartition.WHOLE_BATCH, SchedulingPolicy.SERIAL,
                   ExecutionBackend.EAGER, 2)


def test_microbatch_with_num_ubatches_1_invalid():
    with pytest.raises(ValueError):
        _make_plan(BatchPartition.MICROBATCH, SchedulingPolicy.SERIAL,
                   ExecutionBackend.EAGER, 1)


def test_dbo_with_num_ubatches_3_invalid():
    with pytest.raises(ValueError):
        _make_plan(BatchPartition.MICROBATCH, SchedulingPolicy.DBO,
                   ExecutionBackend.EAGER, 3)


def test_from_mapping_unknown_key_raises():
    with pytest.raises(ValueError):
        ExecutionPlan.from_mapping({
            "batch_partition": "whole_batch",
            "scheduling_policy": "serial",
            "execution_backend": "eager",
            "num_ubatches": 1,
            "unknown_key": 42,
        })


def test_from_mapping_non_mapping_raises_type_error():
    with pytest.raises(TypeError):
        ExecutionPlan.from_mapping("not-a-mapping")


# ---------------------------------------------------------------------------
# Roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "partition,policy,backend,num_ubatches",
    [
        (BatchPartition.WHOLE_BATCH, SchedulingPolicy.SERIAL,
         ExecutionBackend.EAGER, 1),
        (BatchPartition.WHOLE_BATCH, SchedulingPolicy.SERIAL,
         ExecutionBackend.GRAPH, 1),
        (BatchPartition.MICROBATCH, SchedulingPolicy.SERIAL,
         ExecutionBackend.EAGER, 2),
        (BatchPartition.MICROBATCH, SchedulingPolicy.DBO,
         ExecutionBackend.GRAPH, 2),
    ],
)
def test_roundtrip(partition, policy, backend, num_ubatches):
    plan = _make_plan(partition, policy, backend, num_ubatches)
    assert ExecutionPlan.from_mapping(plan.to_mapping()) == plan


# ---------------------------------------------------------------------------
# resolve_execution_plan
# ---------------------------------------------------------------------------


def test_resolve_explicit_plan_takes_precedence():
    explicit = _make_plan(BatchPartition.WHOLE_BATCH, SchedulingPolicy.SERIAL,
                          ExecutionBackend.EAGER, 1)
    vllm_config = _vllm_config(enable_dbo=True)
    afd = _afd_config(execution_plan=explicit.to_mapping())
    assert resolve_execution_plan(vllm_config, afd) == explicit


def test_resolve_enable_dbo():
    vllm_config = _vllm_config(enable_dbo=True)
    plan = resolve_execution_plan(vllm_config, _afd_config())
    assert plan.batch_partition == BatchPartition.MICROBATCH
    assert plan.scheduling_policy == SchedulingPolicy.DBO
    assert plan.num_ubatches == 2


def test_resolve_ubatching_serial():
    vllm_config = _vllm_config(enable_dbo=False, ubatch_size=2,
                               use_ubatching=True)
    plan = resolve_execution_plan(vllm_config, _afd_config())
    assert plan.batch_partition == BatchPartition.MICROBATCH
    assert plan.scheduling_policy == SchedulingPolicy.SERIAL
    assert plan.num_ubatches == 2


def test_resolve_default():
    vllm_config = _vllm_config()
    plan = resolve_execution_plan(vllm_config, _afd_config())
    assert plan.batch_partition == BatchPartition.WHOLE_BATCH
    assert plan.scheduling_policy == SchedulingPolicy.SERIAL
    assert plan.execution_backend == ExecutionBackend.EAGER
    assert plan.num_ubatches == 1


def test_resolve_not_enforce_eager_uses_graph(monkeypatch):
    monkeypatch.delenv("AFD_V41_DECODE_GRAPH", raising=False)
    monkeypatch.delenv("AFD_V41_DBO_GRAPH", raising=False)
    vllm_config = _vllm_config(enforce_eager=False)
    plan = resolve_execution_plan(vllm_config, _afd_config())
    assert plan.execution_backend == ExecutionBackend.GRAPH


def test_resolve_decode_graph_env_uses_graph(monkeypatch):
    monkeypatch.setenv("AFD_V41_DECODE_GRAPH", "1")
    monkeypatch.delenv("AFD_V41_DBO_GRAPH", raising=False)
    vllm_config = _vllm_config(enforce_eager=True)
    plan = resolve_execution_plan(vllm_config, _afd_config())
    assert plan.execution_backend == ExecutionBackend.GRAPH


def test_resolve_dbo_graph_env_uses_graph(monkeypatch):
    monkeypatch.delenv("AFD_V41_DECODE_GRAPH", raising=False)
    monkeypatch.setenv("AFD_V41_DBO_GRAPH", "1")
    vllm_config = _vllm_config(enforce_eager=True, enable_dbo=True)
    plan = resolve_execution_plan(vllm_config, _afd_config())
    assert plan.execution_backend == ExecutionBackend.GRAPH


# ---------------------------------------------------------------------------
# AFDConfig integration
# ---------------------------------------------------------------------------


class TestAFDConfigExecutionPlan:
    def _make_afd_config_cls(self):
        from afd_plugin.config import AFDConfig
        return AFDConfig

    def test_afd_config_parsing_includes_execution_plan(self):
        AFDConfig = self._make_afd_config_cls()
        plan = _make_plan(BatchPartition.MICROBATCH, SchedulingPolicy.DBO,
                          ExecutionBackend.EAGER, 2)
        # AFDConfig is a frozen dataclass: construct it with the plan
        # instead of mutating it after the fact.
        cfg = AFDConfig(execution_plan=plan.to_mapping())
        assert ExecutionPlan.from_mapping(cfg.execution_plan) == plan

    def test_compute_hash_differs_for_different_plans(self):
        AFDConfig = self._make_afd_config_cls()
        cfg_a = AFDConfig(execution_plan=_make_plan(
            BatchPartition.WHOLE_BATCH, SchedulingPolicy.SERIAL,
            ExecutionBackend.EAGER, 1).to_mapping())
        cfg_b = AFDConfig(execution_plan=_make_plan(
            BatchPartition.MICROBATCH, SchedulingPolicy.DBO,
            ExecutionBackend.EAGER, 2).to_mapping())
        assert cfg_a.compute_hash() != cfg_b.compute_hash()
