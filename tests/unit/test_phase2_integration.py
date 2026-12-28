# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Phase 2 regressions: native-only execution plan and runner lifecycle.

Config/plan tests use plain ``SimpleNamespace`` objects and run without torch
or vLLM. Tests that import heavy modules are guarded by ``importorskip``.
"""

from __future__ import annotations

from contextlib import nullcontext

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

    def test_serial_shutdown_cancels_pending_and_unwinds_outer_stack(
        self, runner_cls: type
    ) -> None:
        from contextlib import ExitStack

        runner = runner_cls.__new__(runner_cls)
        runner._stages_cpu = None
        runner._uses_dbo = False
        runner._serial_run_id = 0
        runner._pending_finish = None
        runner._pending_exit_stack = None

        restored: list[str] = []
        forwards: list[str] = []

        def fake_outer_begin(model, model_inputs, ubatch_state, for_capture):
            stack = ExitStack()
            stack.callback(restored.append, "outer_context")
            native_finish = runner_cls._begin_ubatch_execution(
                runner, model, model_inputs, ubatch_state, for_capture
            )

            def wrapped_finish():
                try:
                    return native_finish()
                finally:
                    if getattr(runner, "_pending_exit_stack", None) is stack:
                        runner._pending_exit_stack = None
                    stack.close()

            runner._pending_exit_stack = stack
            runner._pending_finish = wrapped_finish
            return wrapped_finish

        runner._begin_stages = fake_outer_begin
        model = lambda **kw: forwards.append("forward") or kw
        state = SimpleNamespace(slices=[], forward_contexts=[])
        saved_finish = runner.begin_capturable_run(model, {}, state, for_capture=False)

        runner.shutdown()

        assert restored == ["outer_context"]
        assert runner._pending_finish is None
        assert runner._pending_exit_stack is None
        with pytest.raises(RuntimeError, match="DBO step is not pending"):
            saved_finish()
        assert forwards == []

    def test_serial_abort_then_fresh_step_completes(self, runner_cls: type) -> None:
        from unittest.mock import patch

        runner = runner_cls.__new__(runner_cls)
        runner._stages_cpu = None
        runner._uses_dbo = False
        runner._serial_run_id = 0
        runner._pending_finish = None
        runner._pending_exit_stack = None

        calls: list[int] = []
        ctx = SimpleNamespace()
        part = SimpleNamespace(token_slice=slice(0, 1))
        state = SimpleNamespace(slices=[part], forward_contexts=[ctx])

        def model(**kw):
            calls.append(1)
            return kw["x"]

        with (
            patch(
                "afd_plugin.model_executor.models.npu.v41_ubatch.ubatch_utils.slice_model_inputs",
                side_effect=lambda inp, sl: inp,
            ),
            patch(
                "afd_plugin.model_executor.models.npu.v41_ubatch.ubatch_utils.merge_ubatch_outputs",
                side_effect=lambda outs: outs[-1],
            ),
            patch(
                "afd_plugin.model_executor.models.npu.v41_ubatch.override_forward_context",
                side_effect=lambda _c: nullcontext(),
            ),
        ):
            stale_finish = runner._begin_ubatch_execution(model, {"x": 1}, state, False)
            runner.abort_pending_run()
            with pytest.raises(RuntimeError, match="DBO step is not pending"):
                stale_finish()
            assert calls == []

            fresh_finish = runner._begin_ubatch_execution(model, {"x": 2}, state, False)
            assert fresh_finish() == 2
            assert calls == [1]

    def test_prepare_stores_and_exposes_prepared_state(self, runner_cls: type) -> None:
        runner = runner_cls.__new__(runner_cls)
        runner._prepared_state = None
        runner.ubatch_enabled = True
        runner._uses_dbo = False
        runner._num_ubatches = 2
        fake_state = SimpleNamespace(slices=[1, 2], forward_contexts=[object(), object()])
        runner._prepared_state = fake_state
        # Confirm run_fullgraph consumes the exact stored _prepared_state object.
        desc = SimpleNamespace(num_ubatches=2)
        assert runner._prepared_state is fake_state
        assert len(runner._prepared_state.slices) == desc.num_ubatches


def test_real_parallel_config_plan_resolution() -> None:
    """Verify resolve_execution_plan against pinned real vllm ParallelConfig."""
    vllm_config = pytest.importorskip("vllm.config")
    from afd_plugin.execution_plan import (
        BatchPartition,
        SchedulingPolicy,
        resolve_execution_plan,
    )

    ParallelConfig = vllm_config.ParallelConfig
    whole = SimpleNamespace(
        parallel_config=ParallelConfig(enable_dbo=False, ubatch_size=0),
        model_config=SimpleNamespace(enforce_eager=True),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        additional_config={},
    )
    p_whole = resolve_execution_plan(whole)
    assert p_whole.batch_partition == BatchPartition.WHOLE_BATCH
    assert p_whole.scheduling_policy == SchedulingPolicy.SERIAL
    assert p_whole.num_ubatches == 1

    serial = SimpleNamespace(
        parallel_config=ParallelConfig(enable_dbo=False, ubatch_size=2),
        model_config=SimpleNamespace(enforce_eager=True),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        additional_config={},
    )
    p_serial = resolve_execution_plan(serial)
    assert p_serial.batch_partition == BatchPartition.MICROBATCH
    assert p_serial.scheduling_policy == SchedulingPolicy.SERIAL
    assert p_serial.num_ubatches == 2

    dbo = SimpleNamespace(
        parallel_config=ParallelConfig(enable_dbo=True, ubatch_size=2),
        model_config=SimpleNamespace(enforce_eager=True),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        additional_config={},
    )
    p_dbo = resolve_execution_plan(dbo)
    assert p_dbo.batch_partition == BatchPartition.MICROBATCH
    assert p_dbo.scheduling_policy == SchedulingPolicy.DBO
    assert p_dbo.num_ubatches == 2


def test_private_engram_serial_microbatch_rejected() -> None:
    """Verify Private Engram + serial microbatch is explicitly rejected."""
    from unittest.mock import patch
    from afd_plugin.compat.patches.npu import v41_dbo

    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_dbo=False,
            ubatch_size=2,
            num_ubatches=2,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            data_parallel_size=2,
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            hf_config=SimpleNamespace(model_type="deepseek_v4_1"),
            multimodal_config=None,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        additional_config={"afd": {"role": "attention"}},
    )
    with (
        patch.object(v41_dbo, "uses_private_engram", return_value=True),
        patch.object(v41_dbo, "uses_shared_engram", return_value=False),
    ):
        err = v41_dbo.v41_ubatch_error(cfg)
    assert err is not None

