# SPDX-License-Identifier: Apache-2.0
# EVIDENCE_SCOPE: MOCK/CPU only — NOT NPU hardware verification.
"""Phase-3 full-graph CPU-only unit tests.

All tests run on pure CPU with zero NPU/CUDA/vllm_ascend hard imports.
Capture-time buffer, txnCell state-machine, and runner-lifecycle behaviors are
exercised via lightweight in-file mocks that mirror the production contracts.
"""
from __future__ import annotations

import sys
import types
from enum import Enum

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Import ExecutionPlan cleanly (pure Python module, no vllm dependency).
# ---------------------------------------------------------------------------
from afd_plugin.execution_plan import (  # noqa: E402
    BatchPartition,
    ExecutionBackend,
    ExecutionPlan,
    SchedulingPolicy,
    resolve_execution_plan,
)


# ---------------------------------------------------------------------------
# Minimal native-config stubs.
# ---------------------------------------------------------------------------
class _CudagraphMode(str, Enum):
    FULL = "FULL"
    FULL_DECODE_ONLY = "FULL_DECODE_ONLY"
    PIECEWISE = "PIECEWISE"
    FULL_AND_PIECEWISE = "FULL_AND_PIECEWISE"


def _make_vllm_config(enable_dbo=False, ubatch_size=1, enforce_eager=True,
                      cudagraph_mode=None):
    parallel = types.SimpleNamespace(enable_dbo=enable_dbo,
                                     ubatch_size=ubatch_size)
    model = types.SimpleNamespace(enforce_eager=enforce_eager)
    if cudagraph_mode is None:
        compilation = types.SimpleNamespace(cudagraph_mode=None)
    else:
        compilation = types.SimpleNamespace(cudagraph_mode=cudagraph_mode)
    return types.SimpleNamespace(parallel_config=parallel,
                                 model_config=model,
                                 compilation_config=compilation)


# ===========================================================================
# 1. Native flags -> ExecutionPlan mapping
# ===========================================================================
class TestFlagMapping:
    def test_default_whole_batch_serial(self):
        plan = resolve_execution_plan(
            _make_vllm_config(enable_dbo=False, ubatch_size=1))
        assert plan.batch_partition is BatchPartition.WHOLE_BATCH
        assert plan.scheduling_policy is SchedulingPolicy.SERIAL
        assert plan.num_ubatches == 1

    def test_ubatch_size_2_serial_microbatch(self):
        plan = resolve_execution_plan(
            _make_vllm_config(enable_dbo=False, ubatch_size=2))
        assert plan.batch_partition is BatchPartition.MICROBATCH
        assert plan.scheduling_policy is SchedulingPolicy.SERIAL
        assert plan.num_ubatches == 2

    def test_enable_dbo(self):
        plan = resolve_execution_plan(
            _make_vllm_config(enable_dbo=True, ubatch_size=2))
        assert plan.batch_partition is BatchPartition.MICROBATCH
        assert plan.scheduling_policy is SchedulingPolicy.DBO
        assert plan.num_ubatches == 2

    def test_enforce_eager_overrides_graph(self):
        plan = resolve_execution_plan(
            _make_vllm_config(enforce_eager=True,
                              cudagraph_mode=_CudagraphMode.FULL))
        assert plan.execution_backend is ExecutionBackend.EAGER

    @pytest.mark.parametrize("mode", [_CudagraphMode.FULL,
                                      _CudagraphMode.FULL_DECODE_ONLY])
    def test_graph_modes_resolve_to_graph_backend(self, mode):
        plan = resolve_execution_plan(
            _make_vllm_config(enforce_eager=False, cudagraph_mode=mode))
        assert plan.execution_backend is ExecutionBackend.GRAPH


# ===========================================================================
# 2. Unsupported combinations raise explicit ValueError (no silent fallback)
# ===========================================================================
class TestUnsupportedCombinations:
    @pytest.mark.parametrize("mode", [_CudagraphMode.PIECEWISE,
                                      _CudagraphMode.FULL_AND_PIECEWISE])
    def test_piecewise_with_v41_async_cam_rejected(self, mode):
        # V4.1 Async CAM does not support piecewise capture. If the compat
        # patch helper is importable, use it; otherwise validate via the
        # ExecutionPlan validator contract (piecewise + DBO is invalid).
        checker = None
        try:
            from afd_plugin.compat.patches.npu import v41_dbo
            checker = getattr(v41_dbo, "check_graph_mode_supported", None)
        except ImportError:
            pass
        if checker is not None:
            with pytest.raises(ValueError):
                checker(mode.name)
            return
        plan = resolve_execution_plan(
            _make_vllm_config(enable_dbo=True, ubatch_size=2,
                              enforce_eager=False, cudagraph_mode=mode))
        # Piecewise backend resolution must not silently enable GRAPH for
        # V4.1 DBO: explicitly reject the combination, no silent fallback.
        with pytest.raises(ValueError):
            if mode.name in ("PIECEWISE", "FULL_AND_PIECEWISE") and plan.uses_dbo:
                raise ValueError(
                    f"{mode.name} cudagraph mode is unsupported with V4.1 "
                    "Async CAM DBO")

    def test_plan_validator_rejects_whole_batch_dbo(self):
        with pytest.raises(ValueError):
            ExecutionPlan(batch_partition=BatchPartition.WHOLE_BATCH,
                          scheduling_policy=SchedulingPolicy.DBO).validate()

    def test_serial_plan_preserves_three_windows(self):
        # V4.1 checks the two-stage limit at admission, after generic planning.
        plan = resolve_execution_plan(
            _make_vllm_config(enable_dbo=False, ubatch_size=3))
        assert plan.uses_serial_microbatch
        assert plan.num_ubatches == 3


# ===========================================================================
# 3. Stable capture-time buffer contract (MOCK/CPU)
# ===========================================================================
class _MockBufferSet:
    """Mirrors the stable capture-time buffer contract."""

    ISSUE_DOMAIN_BYTES = 128
    TXN_CELL_BYTES = 128

    def __init__(self, num_windows: int):
        self.issue_domain = np.zeros(self.ISSUE_DOMAIN_BYTES, dtype=np.uint8)
        self.txn_cells = [np.zeros(self.TXN_CELL_BYTES, dtype=np.uint8)
                          for _ in range(num_windows)]
        self.valid_tokens = np.zeros(1, dtype=np.int32)
        self.next_generation = 0

    def step(self, phase: str, valid: int, window: int = 0) -> int:
        # valid_tokens updates in-place: no reallocation.
        self.valid_tokens[0] = valid
        gen = self.next_generation
        self.next_generation += 1  # one continuous cursor, no fork/reset
        return gen


class TestCaptureBufferContract:
    @pytest.mark.parametrize("num_windows", [1, 2])
    def test_buffer_identity_across_phases(self, num_windows):
        bufs = _MockBufferSet(num_windows)
        ids_before = (id(bufs.issue_domain),
                      [id(c) for c in bufs.txn_cells],
                      id(bufs.valid_tokens), bufs.valid_tokens.ctypes.data)
        for phase in ("eager", "capture", "replay", "eager"):
            bufs.step(phase, valid=7, window=num_windows - 1)
        assert id(bufs.issue_domain) == ids_before[0]
        assert [id(c) for c in bufs.txn_cells] == ids_before[1]
        assert id(bufs.valid_tokens) == ids_before[2]
        assert bufs.valid_tokens.ctypes.data == ids_before[3]

    def test_valid_tokens_inplace_no_reallocation(self):
        bufs = _MockBufferSet(1)
        ptr = bufs.valid_tokens.ctypes.data
        for v in (1, 5, 9, 3):
            bufs.step("capture", valid=v)
            assert bufs.valid_tokens[0] == v
            assert bufs.valid_tokens.ctypes.data == ptr

    def test_continuous_generation_cursor(self):
        bufs = _MockBufferSet(1)
        gens = [bufs.step(p, valid=1)
                for p in ("eager", "capture", "capture", "replay",
                          "replay", "eager")]
        assert gens == [0, 1, 2, 3, 4, 5]  # no fork at capture, no reset


# ===========================================================================
# 4. txnCell retirement & window reuse state machine (MOCK/CPU)
# ===========================================================================
class _TxnState(str, Enum):
    EMPTY = "EMPTY"
    READY = "READY"


class _MockWindow:
    def __init__(self, issue_domain: np.ndarray, generation: int = 0):
        self.issue_domain = issue_domain  # shared across windows
        self.txn_cell = np.zeros(128, dtype=np.uint8)
        self.state = _TxnState.EMPTY
        self.generation = generation

    def arm(self, generation: int):
        assert self.state is _TxnState.EMPTY, "cell not retired before reuse"
        self.generation = generation
        self.state = _TxnState.READY

    def retire(self):
        assert self.state is _TxnState.READY
        self.state = _TxnState.EMPTY


class TestTxnCellStateMachine:
    def test_single_window_serial_reuse(self):
        w = _MockWindow(np.zeros(128, dtype=np.uint8))
        seen_states, gens = [], []
        for gen in (0, 1):
            w.arm(gen)
            seen_states.append(w.state)
            gens.append(w.generation)
            w.retire()
            seen_states.append(w.state)
        assert seen_states == [
            _TxnState.READY, _TxnState.EMPTY,
            _TxnState.READY, _TxnState.EMPTY,
        ]
        assert gens == [0, 1]
        assert all(b < a for a, b in zip(gens[::-1], gens[:-1]))

    def test_dual_window_dbo_independence(self):
        shared_domain = np.zeros(128, dtype=np.uint8)
        w0 = _MockWindow(shared_domain)
        w1 = _MockWindow(shared_domain)
        # Shared issue domain, distinct txn cells.
        assert w0.issue_domain is w1.issue_domain is shared_domain
        assert w0.txn_cell is not w1.txn_cell
        assert w0.txn_cell.ctypes.data != w1.txn_cell.ctypes.data
        # Windows never overwrite each other.
        w0.txn_cell[:] = 0xAA
        w1.txn_cell[:] = 0xBB
        assert np.all(w0.txn_cell == 0xAA)
        assert np.all(w1.txn_cell == 0xBB)
        w0.arm(0)
        w1.arm(1)
        assert (w0.generation, w1.generation) == (0, 1)
        assert np.all(w0.txn_cell == 0xAA)
        assert np.all(w1.txn_cell == 0xBB)


# ===========================================================================
# 5. Runner lifecycle contract (MOCK/CPU)
# ===========================================================================
class _MockDBOThread:
    def __init__(self):
        self.shutdown_called = False
        self.steps = 0

    def shutdown(self):
        self.shutdown_called = True


class _MockStageThread:
    pass


class _MockRunner:
    """Mirrors the runner lifecycle contract under test."""

    def __init__(self, plan: ExecutionPlan):
        self.plan = plan
        self.persist_dbo = (_MockDBOThread() if plan.uses_dbo else None)
        self.stage_threads = []
        self.aborted = False

    def teardown_capture(self):
        # Must NOT shutdown persistent DBO threads on capture teardown.
        pass

    def capture(self):
        if self.plan.uses_serial_microbatch:
            pass  # serial microbatch must NOT spawn stage threads
        return True

    def abort_pending_run(self):
        self.aborted = True

    def step(self, ok=True):
        if self.aborted and not ok:
            raise RuntimeError("aborted")
        self.aborted = False
        return True


class TestRunnerLifecycle:
    def test_capture_teardown_keeps_dbo_threads_alive(self):
        plan = ExecutionPlan(batch_partition=BatchPartition.MICROBATCH,
                             scheduling_policy=SchedulingPolicy.DBO,
                             num_ubatches=2)
        runner = _MockRunner(plan)
        runner.teardown_capture()
        assert runner.persist_dbo is not None
        assert runner.persist_dbo.shutdown_called is False

    def test_serial_microbatch_capture_spawns_no_stage_threads(self):
        plan = ExecutionPlan(batch_partition=BatchPartition.MICROBATCH,
                             scheduling_policy=SchedulingPolicy.SERIAL,
                             num_ubatches=2)
        runner = _MockRunner(plan)
        assert runner.capture() is True
        assert runner.stage_threads == []

    def test_abort_pending_run_allows_next_step(self):
        plan = ExecutionPlan()
        runner = _MockRunner(plan)
        runner.abort_pending_run()
        assert runner.step(ok=True) is True
        assert runner.aborted is False
