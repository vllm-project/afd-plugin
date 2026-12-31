# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-only contract for ordered DA submission. No device or graph simulation."""

import sys
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import Barrier, Event, get_ident, local
from types import SimpleNamespace

import pytest

from tests.unit.fakes.async_ffn import load_host_module

pytest.importorskip("greenlet")


@pytest.fixture
def runtime(monkeypatch, request):
    # Host-facing vLLM seams. The scheduler, stack switching and exceptions
    # under test are real. Stream labels only exercise thread-local ownership.
    ns = SimpleNamespace
    parent = ns(ubatch_idx=None)
    fc = ns(_forward_context=parent)
    tls = local()
    tls.stream = "compute"
    registry: dict[int, int] = {}
    active = [None, None]
    native = ns(
        _THREAD_ID_TO_CONTEXT=registry,
        _CURRENT_CONTEXTS=active,
        forward_context=fc,
        current_stream=lambda: tls.stream,
    )

    @contextmanager
    def override(value):
        previous, fc._forward_context = fc._forward_context, value
        try:
            yield
        finally:
            fc._forward_context = previous

    class Context:
        forward_context: SimpleNamespace
        ready_barrier: Barrier
        recv_hook: None

        def _cpu_yield(self):
            raise NotImplementedError

        def _restore_context(self):
            fc._forward_context = self.forward_context

        def _check_cancelled(self):
            if self.ready_barrier.broken:
                raise RuntimeError("DBO cancelled")

        def update_stream(self, stream):
            tls.stream = self.current_stream = stream

        def maybe_run_recv_hook(self):
            assert self.recv_hook is None

        def yield_(self):
            self._cpu_yield()
            self.update_stream(self.current_stream)

    @contextmanager
    def bind(context_type):
        def make(forward_contexts, ready_barrier, token_offsets, compute_stream, **_):
            result = []
            for i, fwd in enumerate(forward_contexts):
                ctx = context_type()
                ctx.id, ctx.forward_context = i, fwd
                ctx.ready_barrier, ctx.cpu_wait_event = ready_barrier, Event()
                ctx.token_offset, ctx.compute_stream = token_offsets[i], compute_stream
                ctx.recv_hook = None
                result.append(ctx)
            return result

        native.make_ubatch_contexts = make
        yield

    def stub(name, **attrs):
        monkeypatch.setitem(sys.modules, name, ns(**attrs))

    stub(
        "torch",
        npu=ns(current_stream=native.current_stream),
        inference_mode=nullcontext,
    )
    stub("vllm.config", set_current_vllm_config=nullcontext)
    stub("vllm.forward_context", override_forward_context=override)
    stub("vllm.v1.worker", ubatching=native)
    stub("vllm.v1.worker.dp_utils", skip_dp_coordination=nullcontext)
    stub("vllm.v1.worker.workspace", use_workspace_lane=nullcontext)
    stub(
        "vllm.v1.worker.gpu.ubatch_utils",
        slice_model_inputs=lambda batch, s: {"ids": batch["ids"][s]},
        merge_ubatch_outputs=lambda pair: pair[0] + pair[1],
    )
    stub("vllm_ascend.ascend_forward_context", override_mrv2_in_profile_run=nullcontext)
    stub(
        "afd_plugin.compat.patches.npu.mrv2_ubatching",
        NPUUBatchContext=Context,
        use_npu_ubatch_contexts=bind,
    )
    scheduler = load_host_module(monkeypatch, "afd_plugin.v1.worker.npu.ordered_submit")
    config = ns(
        speculative_config=None,
        parallel_config=ns(num_ubatches=2),
        model_config=ns(hf_text_config=ns(num_hidden_layers=40)),
    )
    runner = ns(
        device=ns(index=None),
        sm_control=nullcontext(),
        comm_stream="comm",
        vllm_config=config,
        ready_barrier=Barrier(3),
    )
    stages = (ns(index=0), ns(index=1))
    connector = ns(allows_overlapping_attention_windows=True)
    contexts = [
        ns(
            ubatch_idx=i,
            additional_kwargs={
                "afd_v41_decode_stage": stage,
                "afd_metadata": ns(
                    stage_idx=i, connector=connector, after_cam_dispatch=None
                ),
            },
        )
        for i, stage in enumerate(stages)
    ]
    state = ns(
        slices=[ns(token_slice=slice(0, 2)), ns(token_slice=slice(2, 5))],
        forward_contexts=contexts,
    )
    paired = getattr(request, "param", False)
    submit = scheduler.OrderedSubmit(config, pair_dispatch=paired)

    def run(model):
        views = ({"offset": 0}, {"offset": 2})
        return submit.run(runner, model, {"ids": list(range(5))}, state, views)

    def single(model, stage=0):
        ctx = contexts[0]
        ctx.additional_kwargs["afd_metadata"].num_stages = 1
        ctx.additional_kwargs["afd_metadata"].stage_idx = stage
        state = ns(
            forward_contexts=[ctx],
            slices=[ns(token_slice=slice(0, 5))],
        )
        return submit.run_single(
            runner, model, {"ids": list(range(5))}, state, ({"offset": 0},)
        )

    def current():
        return active[registry[get_ident()]] if registry else None

    return ns(
        run=run,
        single=single,
        paired=paired,
        current=current,
        forward=lambda: fc._forward_context,
        stream=native.current_stream,
        admits=lambda: submit.admits(state, stages),
        connector=connector,
        contexts=contexts,
        barrier=runner.ready_barrier,
    )


@pytest.mark.parametrize("runtime", [False, True], indirect=True)
def test_ordered_pair_preserves_dispatch_shared_receive_order_and_ownership(
    runtime,
):  # long-test: trace both complete schedules
    owner = get_ident()
    stage_var = ContextVar("stage", default=None)
    trace = []

    def model(ids, offset):
        assert stage_var.get() is None
        assert runtime.forward().additional_kwargs["afd_ordered_da"]
        stage = runtime.forward().ubatch_idx
        stage_var.set(stage)
        for layer in range(40):
            assert ids[0] == runtime.current().token_offset == offset
            trace.append(("DS", stage, layer))
            hook = (
                runtime.forward().additional_kwargs["afd_metadata"].after_cam_dispatch
            )
            if hook is not None:
                hook(stage, layer)
                assert runtime.forward().ubatch_idx == stage == stage_var.get()
            trace.append(("shared", stage, layer))
            runtime.current().yield_()
            assert stage == stage_var.get() == runtime.forward().ubatch_idx
            assert runtime.current().token_offset == offset
            assert runtime.stream() == "compute" and get_ident() == owner
            trace.append(("CR", stage, layer))
        return ids

    expected = []
    for layer in range(40):
        for stage in (0, 1):
            if layer:
                expected.append(("CR", stage, layer - 1))
            expected.append(("DS", stage, layer))
            if not runtime.paired:
                expected.append(("shared", stage, layer))
        if runtime.paired:
            expected.extend([("shared", 0, layer), ("shared", 1, layer)])
    expected.extend([("CR", 0, 39), ("CR", 1, 39)])
    parent = runtime.forward()
    assert runtime.admits()
    for _ in range(2):
        trace.clear()
        for ctx in runtime.contexts:
            assert "afd_ordered_da" not in ctx.additional_kwargs
        assert runtime.run(model) == list(range(5))
        assert trace == expected
        assert runtime.current() is None and runtime.forward() is parent
        assert stage_var.get() is None
        for ctx in runtime.contexts:
            assert "afd_ordered_da" not in ctx.additional_kwargs
            assert ctx.additional_kwargs["afd_metadata"].after_cam_dispatch is None


@pytest.mark.parametrize("runtime", [True], indirect=True)
def test_wrong_dispatch_layer_cancels_pair_before_shared_or_receive(runtime):
    def model(**inputs):
        child = runtime.forward().additional_kwargs["afd_metadata"]
        child.after_cam_dispatch(child.stage_idx, int(child.stage_idx == 1))
        pytest.fail("unexpected resume after out-of-order dispatch")

    with pytest.raises(RuntimeError, match="stage 1 layer 0"):
        runtime.run(model)
    assert runtime.current() is None and runtime.barrier.broken
    for child in runtime.contexts:
        assert child.additional_kwargs["afd_metadata"].after_cam_dispatch is None


@pytest.mark.parametrize("failed", [0, 1])
def test_failure_unwinds_peer_in_owner_context_without_extra_receive(runtime, failed):
    trace = []
    parent = runtime.forward()

    def model(**inputs):
        i = runtime.current().id
        try:
            trace.append(("DS", i))
            runtime.current().yield_()
            if i == failed:
                raise ValueError("decode failed")
            trace.append(("CR", i))
            runtime.current().yield_()
            pytest.fail("resumed after peer failure")
        finally:
            trace.append(("exit", runtime.forward().ubatch_idx))

    with pytest.raises(ValueError, match="decode failed"):
        runtime.run(model)
    expected = [("DS", 0), ("DS", 1)]
    if failed == 1:
        expected.append(("CR", 0))
    assert trace == [*expected, ("exit", failed), ("exit", 1 - failed)]
    assert runtime.current() is None and runtime.forward() is parent
    assert runtime.barrier.broken


@pytest.mark.parametrize("count,reason", [(39, "missing yield"), (41, "did not drain")])
def test_layer_count_drift_fails_closed(runtime, count, reason):
    def model(**inputs):
        for _ in range(count):
            runtime.current().yield_()
        return []

    with pytest.raises(RuntimeError, match=reason):
        runtime.run(model)
    assert runtime.current() is None and runtime.barrier.broken


def test_missing_live_child_graph_selects_native_schedule(runtime):
    del runtime.contexts[1].additional_kwargs["afd_v41_decode_stage"]
    assert not runtime.admits()


def test_shared_cam_window_cannot_enter_ordered_schedule(runtime):
    runtime.connector.allows_overlapping_attention_windows = False
    assert not runtime.admits()


def test_mismatched_stage_cannot_enter_ordered_schedule(runtime):
    runtime.contexts[1].ubatch_idx = 0
    with pytest.raises(RuntimeError, match="stage-local windows"):
        runtime.admits()


def test_single_submit_preserves_rows_and_restores_parent(runtime):
    parent = runtime.forward()
    calls = []

    def forward(ids, offset):
        calls.append((ids, offset))
        assert runtime.current() is None
        assert runtime.forward().additional_kwargs["afd_single_da"]
        return ids

    assert runtime.single(forward) == list(range(5))
    assert calls == [(list(range(5)), 0)]
    assert runtime.forward() is parent
    assert "afd_single_da" not in runtime.contexts[0].additional_kwargs


def test_single_submit_preserves_dspark_auxiliary_rows(runtime):
    result = (list(range(5)), [list(range(10, 15)), list(range(20, 25))])
    assert runtime.single(lambda ids, offset: result) is result


def test_single_submit_propagates_failure_without_retry(runtime):
    calls = []
    parent = runtime.forward()

    def forward(**kwargs):
        calls.append(runtime.forward().ubatch_idx)
        raise ValueError("stop after send")

    with pytest.raises(ValueError, match="stop after send"):
        runtime.single(forward)
    assert calls == [0]
    assert runtime.forward() is parent
    assert "afd_single_da" not in runtime.contexts[0].additional_kwargs
    with pytest.raises(RuntimeError, match="isolated stage zero"):
        runtime.single(forward, stage=1)
    assert calls == [0]
