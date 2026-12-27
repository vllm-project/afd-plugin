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


def _vllm_config(enable_dbo=False, ubatch_size=None, enforce_eager=True,
                 cudagraph_mode=None):
    """Mirror the native vLLM fields read by ``resolve_execution_plan``.

    ``ubatch_size=None`` is vLLM's default (no ``--ubatch-size`` flag).
    ``cudagraph_mode`` is ``None`` when no native mode is configured.
    """
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_dbo=enable_dbo,
            ubatch_size=ubatch_size,
        ),
        model_config=SimpleNamespace(enforce_eager=enforce_eager),
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
    )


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


# ---------------------------------------------------------------------------
# resolve_execution_plan(vllm_config): native flag mapping
# ---------------------------------------------------------------------------


def test_resolve_default_whole_batch_serial():
    plan = resolve_execution_plan(_vllm_config())
    assert plan.batch_partition == BatchPartition.WHOLE_BATCH
    assert plan.scheduling_policy == SchedulingPolicy.SERIAL
    assert plan.execution_backend == ExecutionBackend.EAGER
    assert plan.num_ubatches == 1
    assert plan.uses_microbatch is False
    assert plan.uses_dbo is False


@pytest.mark.parametrize("ubatch_size", [0, 1])
def test_resolve_ubatch_size_0_or_1_is_whole_batch(ubatch_size):
    plan = resolve_execution_plan(_vllm_config(ubatch_size=ubatch_size))
    assert plan.batch_partition == BatchPartition.WHOLE_BATCH
    assert plan.scheduling_policy == SchedulingPolicy.SERIAL
    assert plan.num_ubatches == 1


def test_resolve_ubatch_size_2_serial_microbatch():
    # Native ``--ubatch-size 2``.
    plan = resolve_execution_plan(_vllm_config(ubatch_size=2))
    assert plan.batch_partition == BatchPartition.MICROBATCH
    assert plan.scheduling_policy == SchedulingPolicy.SERIAL
    assert plan.execution_backend == ExecutionBackend.EAGER
    assert plan.num_ubatches == 2
    assert plan.uses_serial_microbatch is True
    assert plan.uses_dbo is False


def test_resolve_enable_dbo_microbatch_dbo():
    # Native ``--enable-dbo``: two ubatches, DBO scheduling.
    plan = resolve_execution_plan(_vllm_config(enable_dbo=True))
    assert plan.batch_partition == BatchPartition.MICROBATCH
    assert plan.scheduling_policy == SchedulingPolicy.DBO
    assert plan.execution_backend == ExecutionBackend.EAGER
    assert plan.num_ubatches == 2
    assert plan.uses_dbo is True


def test_resolve_enable_dbo_wins_over_ubatch_size():
    plan = resolve_execution_plan(_vllm_config(enable_dbo=True, ubatch_size=2))
    assert plan.scheduling_policy == SchedulingPolicy.DBO
    assert plan.num_ubatches == 2


@pytest.mark.parametrize("ubatch_size", [3, 4])
def test_resolve_generic_ubatch_size_preserves_width(ubatch_size):
    # Generic resolver preserves multi-window widths (e.g. CAM V2 DA 3-window).
    # V4.1 == 2 is enforced strictly inside v41_ubatch_error().
    plan = resolve_execution_plan(_vllm_config(ubatch_size=ubatch_size))
    assert plan.batch_partition == BatchPartition.MICROBATCH
    assert plan.scheduling_policy == SchedulingPolicy.SERIAL
    assert plan.num_ubatches == ubatch_size


def test_resolve_negative_ubatch_size_raises():
    with pytest.raises(ValueError, match="non-negative"):
        resolve_execution_plan(_vllm_config(ubatch_size=-1))


def test_resolve_enforce_eager_keeps_eager_with_graph_mode():
    plan = resolve_execution_plan(
        _vllm_config(enforce_eager=True, cudagraph_mode="PIECEWISE"))
    assert plan.execution_backend == ExecutionBackend.EAGER


def test_resolve_not_enforce_eager_without_graph_mode_stays_eager():
    plan = resolve_execution_plan(
        _vllm_config(enforce_eager=False, cudagraph_mode=None))
    assert plan.execution_backend == ExecutionBackend.EAGER


@pytest.mark.parametrize(
    "mode",
    ["FULL", "FULL_DECODE_ONLY", "PIECEWISE", "FULL_AND_PIECEWISE"],
)
def test_resolve_native_cudagraph_mode_uses_graph(mode):
    plan = resolve_execution_plan(
        _vllm_config(enforce_eager=False, cudagraph_mode=mode))
    assert plan.execution_backend == ExecutionBackend.GRAPH
    assert plan.uses_graph is True


def test_resolve_native_cudagraph_enum_name_uses_graph():
    # vLLM passes a ``CUDAGraphMode`` enum; use its ``.name``.
    plan = resolve_execution_plan(_vllm_config(
        enforce_eager=False,
        cudagraph_mode=SimpleNamespace(name="PIECEWISE"),
    ))
    assert plan.execution_backend == ExecutionBackend.GRAPH


def test_resolve_none_mode_falls_back_to_eager():
    plan = resolve_execution_plan(
        _vllm_config(enforce_eager=False, cudagraph_mode="NONE"))
    assert plan.execution_backend == ExecutionBackend.EAGER


# ---------------------------------------------------------------------------
# Strict num_ubatches validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [True, False, 2.9, 2.0, "2", 0, -1])
def test_num_ubatches_rejects_non_positive_int(bad):
    with pytest.raises(ValueError):
        ExecutionPlan(
            batch_partition=BatchPartition.MICROBATCH,
            scheduling_policy=SchedulingPolicy.SERIAL,
            execution_backend=ExecutionBackend.EAGER,
            num_ubatches=bad,
        )


def test_num_ubatches_accepts_positive_int():
    plan = ExecutionPlan(num_ubatches=1)
    assert plan.num_ubatches == 1
    assert type(plan.num_ubatches) is int


# ---------------------------------------------------------------------------
# AFDConfig: public execution_plan entry is removed
# ---------------------------------------------------------------------------


class TestAFDConfigExecutionPlanRemoved:
    def test_afd_config_rejects_public_execution_plan(self):
        from afd_plugin.config import AFDConfig

        with pytest.raises(TypeError):
            AFDConfig(execution_plan={
                "batch_partition": "whole_batch",
                "scheduling_policy": "serial",
                "execution_backend": "eager",
                "num_ubatches": 1,
            })

    def test_afd_config_dataclass_has_no_execution_plan_field(self):
        import dataclasses

        from afd_plugin.config import AFDConfig

        assert "execution_plan" not in {
            f.name for f in dataclasses.fields(AFDConfig)
        }
