# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the v4.1 serial microbatch execution path.

Pure CPU tests against the real modules
``afd_plugin.model_executor.models.npu.v41_microbatch`` and
``...npu.v41_ubatch``; no torch_npu / NPU device required.
"""

import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_ascend")

from afd_plugin.model_executor.models.npu import v41_microbatch  # noqa: E402
from afd_plugin.model_executor.models.npu import v41_ubatch  # noqa: E402


# ---------------------------------------------------------------------------
# current_ubatch_index
# ---------------------------------------------------------------------------


class TestCurrentUbatchIndex:
    def test_uses_forward_context_when_dbo_disabled(self, monkeypatch):
        import vllm.v1.worker.ubatching as ub

        monkeypatch.setattr(ub, "dbo_enabled", lambda: False)
        monkeypatch.setattr(
            v41_microbatch,
            "get_forward_context",
            lambda: SimpleNamespace(ubatch_idx=1),
        )
        assert v41_microbatch.current_ubatch_index() == 1

    def test_none_ubatch_idx_maps_to_zero(self, monkeypatch):
        import vllm.v1.worker.ubatching as ub

        monkeypatch.setattr(ub, "dbo_enabled", lambda: False)
        monkeypatch.setattr(
            v41_microbatch,
            "get_forward_context",
            lambda: SimpleNamespace(ubatch_idx=None),
        )
        assert v41_microbatch.current_ubatch_index() == 0

    def test_uses_dbo_ubatch_id_when_dbo_enabled(self, monkeypatch):
        import vllm.v1.worker.ubatching as ub

        monkeypatch.setattr(ub, "dbo_enabled", lambda: True)
        monkeypatch.setattr(v41_microbatch, "dbo_current_ubatch_id", lambda: 1)
        assert v41_microbatch.current_ubatch_index() == 1


# ---------------------------------------------------------------------------
# V41AttentionStates
# ---------------------------------------------------------------------------


class _StubSharedState:
    def __init__(self, tag):
        self.tag = tag
        self.resets = 0

    def reset(self):
        self.resets += 1


class TestV41AttentionStates:
    def test_states_tuple_holds_two_entries(self):
        first = SimpleNamespace(
            topk_indices=torch.zeros(2, 2, dtype=torch.int64),
            candidates=torch.zeros(2, 2),
            candidate_lengths=None,
            topk_lengths=None,
        )
        states = v41_microbatch.V41AttentionStates(first)
        assert len(states.states) == 2
        assert states.states[0] is first

    def test_current_selects_by_ubatch_index(self, monkeypatch):
        states = SimpleNamespace(states=(_StubSharedState(0), _StubSharedState(1)))
        monkeypatch.setattr(
            v41_microbatch, "current_ubatch_index", lambda: 1
        )
        assert v41_microbatch.V41AttentionStates.current(states).tag == 1

    def test_current_rejects_out_of_range_index(self, monkeypatch):
        states = SimpleNamespace(states=(_StubSharedState(0), _StubSharedState(1)))
        monkeypatch.setattr(
            v41_microbatch, "current_ubatch_index", lambda: 2
        )
        with pytest.raises(IndexError):
            v41_microbatch.V41AttentionStates.current(states)

    def test_reset_targets_current_state(self, monkeypatch):
        states = SimpleNamespace(states=(_StubSharedState(0), _StubSharedState(1)))
        states.current = lambda: v41_microbatch.V41AttentionStates.current(states)
        states.reset = lambda: v41_microbatch.V41AttentionStates.reset(states)
        monkeypatch.setattr(
            v41_microbatch, "current_ubatch_index", lambda: 0
        )
        states.reset()
        assert states.states[0].resets == 1
        assert states.states[1].resets == 0


# ---------------------------------------------------------------------------
# _empty_replay
# ---------------------------------------------------------------------------


def _patch_dbo_hooks(monkeypatch, calls):
    def _hook(*args, **kwargs):
        calls.append("recv")

    def _yield(*args, **kwargs):
        calls.append("yield")

    monkeypatch.setattr(
        v41_ubatch, "dbo_maybe_run_recv_hook", _hook, raising=False
    )
    monkeypatch.setattr(v41_ubatch, "dbo_yield", _yield, raising=False)


def _replay_inputs():
    """Match the exact _empty_replay signature:
    (model, layers, hidden, pre_mix, positions, ids)."""
    model = SimpleNamespace(
        decoder_replay_start=0, end_layer=2, aux_hidden_state_layers=[]
    )
    layers = SimpleNamespace(write_batch_kv=None)
    hidden = torch.zeros(2, 4)
    pre_mix = torch.zeros(2, 4)
    positions = torch.zeros(2, dtype=torch.int64)
    ids = torch.zeros(2, dtype=torch.int64)
    return model, layers, hidden, pre_mix, positions, ids


class TestEmptyReplay:
    def test_serial_replay_skips_dbo_hooks(self, monkeypatch):
        calls = []
        _patch_dbo_hooks(monkeypatch, calls)
        v41_ubatch._empty_replay(*_replay_inputs(), use_dbo=False)
        assert calls == []

    def test_dbo_replay_runs_recv_hook_and_yield(self, monkeypatch):
        calls = []
        _patch_dbo_hooks(monkeypatch, calls)
        v41_ubatch._empty_replay(*_replay_inputs(), use_dbo=True)
        assert "recv" in calls
        assert "yield" in calls


# ---------------------------------------------------------------------------
# DeepseekV41UBatchRunner serial path
# ---------------------------------------------------------------------------


class _ForbiddenStageThreads:
    def __init__(self, *args, **kwargs):
        raise AssertionError(
            "serial path must not allocate V41StageThreads"
        )


class TestUBatchRunnerSerialPath:
    def test_serial_path_runs_stages_in_caller_thread(self, monkeypatch):
        monkeypatch.setattr(
            v41_ubatch, "V41StageThreads", _ForbiddenStageThreads,
            raising=False,
        )
        caller_thread = threading.get_ident()
        order = []

        def model(**kwargs):
            order.append((kwargs["idx"], threading.get_ident()))
            return f"stage{kwargs['idx']}"

        slices = [
            SimpleNamespace(token_slice=SimpleNamespace(start=0)),
            SimpleNamespace(token_slice=SimpleNamespace(start=1)),
        ]
        contexts = [object(), object()]
        ubatch_state = SimpleNamespace(slices=slices, forward_contexts=contexts)
        monkeypatch.setattr(
            v41_ubatch.ubatch_utils,
            "slice_model_inputs",
            lambda inputs, token_slice: dict(idx=token_slice.start),
        )
        monkeypatch.setattr(
            v41_ubatch.ubatch_utils,
            "merge_ubatch_outputs",
            lambda outputs: outputs,
        )
        monkeypatch.setattr(
            v41_ubatch, "override_forward_context", lambda ctx: nullcontext()
        )
        runner = object.__new__(v41_ubatch.DeepseekV41UBatchRunner)
        runner._uses_dbo = False
        runner._pending_finish = None
        # Exact signature: (model, model_inputs, ubatch_state, for_capture).
        finish = runner._begin_ubatch_execution(model, {}, ubatch_state, False)
        result = finish()
        assert [idx for idx, _ in order] == [0, 1]
        assert all(tid == caller_thread for _, tid in order)
        # Outputs merge cleanly into a single result object.
        assert result == ["stage0", "stage1"]
        assert runner._pending_finish is None
