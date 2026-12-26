# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Phase 2 regressions: native-only execution plan and runner lifecycle.

Config/plan tests use plain ``SimpleNamespace`` objects and run without torch
or vLLM. Tests that import heavy modules are guarded by ``importorskip``.
"""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from afd_plugin.config import parse_afd_config
from afd_plugin.execution_plan import ExecutionPlan, resolve_execution_plan
from afd_plugin.model_executor.models.npu.v41_threads import V41StageThreads

_LEGACY_ENV = ("AFD_V41_DBO_GRAPH", "AFD_V41_DECODE_GRAPH", "P2_V41_DBO")


def _config(*, enable_dbo=False, ubatch_size=0, enforce_eager=True,
            cudagraph_mode="NONE", afd=None) -> SimpleNamespace:
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_dbo=enable_dbo, ubatch_size=ubatch_size),
        model_config=SimpleNamespace(enforce_eager=enforce_eager),
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
    )
    if afd is not None:
        config.additional_config = {"afd": afd}
    return config


def _shape(config) -> tuple[str, str, int]:
    plan = resolve_execution_plan(config)
    plan.validate()
    return (plan.batch_partition.value, plan.scheduling_policy.value,
            plan.num_ubatches)


def _decode_graphs():
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from afd_plugin.model_executor.models.npu.v41_decode_graph import (
        enable_decode_graphs,
    )
    return enable_decode_graphs


# 1. The public execution_plan config entry is rejected.
@pytest.mark.parametrize("as_object", [False, True])
def test_public_execution_plan_is_rejected(as_object: bool) -> None:
    afd = {"connector": "CAMAsyncAFDConnector", "execution_plan": {"num_ubatches": 2}}
    source: object = _config(afd=afd) if as_object else {"afd": afd}
    with pytest.raises(ValueError, match="execution_plan.*has been removed"):
        parse_afd_config(source, validate=False)


# 2. Legacy opt-in env vars no longer have any effect.
@pytest.mark.parametrize("value", ["", "0", "1"])
def test_legacy_env_vars_are_ignored(monkeypatch, value: str) -> None:
    enable_decode_graphs = _decode_graphs()
    for name in _LEGACY_ENV:
        monkeypatch.setenv(name, value)
    cases = [
        (_config(), ("whole_batch", "serial", 1)),
        (_config(ubatch_size=2), ("microbatch", "serial", 2)),  # not forced to DBO
        (_config(enable_dbo=True), ("microbatch", "dbo", 2)),
    ]
    for config, expected in cases:
        assert _shape(config) == expected
        assert enable_decode_graphs(config) is False


# 3. Native vLLM flags are the single source of truth.
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_config(), ("whole_batch", "serial", 1)),
        (_config(ubatch_size=2), ("microbatch", "serial", 2)),
        (_config(enable_dbo=True), ("microbatch", "dbo", 2)),
    ],
)
def test_native_config_chain(config, expected) -> None:
    assert _shape(config) == expected


@pytest.mark.parametrize("cudagraph_mode",
                         ["EAGER", "NONE", "FULL", "FULL_DECODE_ONLY"])
@pytest.mark.parametrize("enforce_eager", [True, False])
def test_decode_graphs_are_retired(monkeypatch, enforce_eager, cudagraph_mode) -> None:
    enable_decode_graphs = _decode_graphs()
    for name in _LEGACY_ENV:
        monkeypatch.setenv(name, "1")
    config = _config(enforce_eager=enforce_eager, cudagraph_mode=cudagraph_mode)
    # Not vacuous: FULL* is a real GRAPH backend for the plan when not eager.
    assert resolve_execution_plan(config).uses_graph is (
        not enforce_eager and cudagraph_mode.startswith("FULL"))
    assert enable_decode_graphs(config) is False
    assert enable_decode_graphs(None) is False


# 4. num_ubatches is a strict positive int.
@pytest.mark.parametrize("bad", [True, False, 2.9, 2.0, "2", 0, -1])
def test_num_ubatches_is_strictly_validated(bad) -> None:
    with pytest.raises(ValueError, match="num_ubatches must be a positive integer"):
        ExecutionPlan(num_ubatches=bad)
    assert ExecutionPlan(num_ubatches=2).num_ubatches == 2


# 5. The compatibility gate is standalone and orthogonal to V41NumericPolicy.
class TestV41RoutingScope:
    @pytest.fixture(scope="class", autouse=True)
    def _requires_ascend(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("vllm")
        pytest.importorskip("vllm_ascend")

    @pytest.fixture
    def gate(self):
        from afd_plugin.model_executor.models.npu.deepseek_v41 import (
            _is_verified_stable_v41_routing_scope,
        )
        return _is_verified_stable_v41_routing_scope

    @staticmethod
    def _config(**override) -> SimpleNamespace:
        merged = {"async_dp": False, "enforce_eager": False, "cam_version": "v1",
                  "attention_topology": "single", "dynamicQuant": 1}
        merged.update(override)
        enforce_eager, async_dp = merged.pop("enforce_eager"), merged.pop("async_dp")
        return _config(enforce_eager=bool(enforce_eager),
                       afd={"async_dp": async_dp, "connector_extra_config": merged})

    def test_baseline_scope_is_rejected(self, gate) -> None:
        assert gate(self._config()) is False

    @pytest.mark.parametrize("override", [
        {"cam_version": "v2", "cam_v2_pd_role": "pa"},
        {"attention_topology": "mixed"},
        {"async_dp": True},
        {"enforce_eager": True},
        {"dynamicQuant": 0},
    ])
    def test_partial_scope_is_rejected(self, gate, override: dict) -> None:
        assert gate(self._config(**override)) is False

    def test_verified_mixed_cam_v2_scope_is_accepted(self, gate) -> None:
        assert gate(self._config(
            cam_version="v2", cam_v2_pd_role="pa", attention_topology="mixed",
            async_dp=True, dynamicQuant=0, enforce_eager=True)) is True

    def test_numeric_policy_has_no_coupling(self) -> None:
        from afd_plugin.model_executor.models.npu import v41_numeric_policy

        tree = ast.parse(inspect.getsource(v41_numeric_policy))  # code, not docstrings
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
        for coupling in ("routing_scope", "cam_version", "async_dp", "enforce_eager"):
            assert coupling not in names, coupling


# 6. Runner lifecycle.
def test_stage_threads_abort_keeps_persistent_threads_alive() -> None:
    threads = V41StageThreads(timeout_s=1.0)
    abort_fn = Mock()
    threads.abort(abort_fn)
    abort_fn.assert_called_once_with()
    assert threads.cancelled is False
    assert threads._closed is False
    threads.check_open()  # still reusable
    # A failing abort still tears the lanes down for good.
    with pytest.raises(RuntimeError):
        threads.abort(Mock(side_effect=RuntimeError("boom")))
    assert threads._closed is True
    with pytest.raises(RuntimeError):
        threads.check_open()


class TestDeepseekV41UBatchRunnerLifecycle:
    @pytest.fixture(scope="class", autouse=True)
    def _requires_ascend(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("vllm")
        pytest.importorskip("vllm_ascend")

    @pytest.fixture
    def runner_cls(self) -> type:
        try:
            from afd_plugin.model_executor.models.npu.v41_ubatch import (
                DeepseekV41UBatchRunner,
            )
        except ImportError as exc:  # unpinned vllm/vllm_ascend in this checkout
            pytest.skip(f"v41_ubatch does not import here: {exc}")
        return DeepseekV41UBatchRunner

    def test_abort_without_pending_run_is_a_noop(self, runner_cls: type) -> None:
        runner = runner_cls.__new__(runner_cls)  # skip the device-bound __init__
        runner._stages_cpu = SimpleNamespace(abort=Mock(), stop=Mock())
        runner._pending_finish = None
        runner.abort_pending_run()
        runner._stages_cpu.abort.assert_not_called()
        runner._stages_cpu.stop.assert_not_called()
        assert runner._pending_finish is None
        # Graph-capture teardown must never close the persistent stage threads.
        assert ".stop(" not in inspect.getsource(runner_cls.abort_pending_run)

    def test_prepare_stores_the_returned_state(self, runner_cls: type) -> None:
        # Device-free check: the returned local is the one that is stored.
        source = inspect.getsource(runner_cls.prepare)
        tail = source[source.rindex("prepared = "):]
        assert "self._prepared_state = prepared\n" in tail
        assert tail.rstrip().endswith("return prepared")
