# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU row/storage contracts with native imports replaced at module boundaries.

Tensor operations and AFD metadata materialization are real. The DSA builder
double models 7dcdb690's padded/actual row contract, not its NPU operators.
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from contextvars import ContextVar
from enum import Enum
from pathlib import Path
from threading import Barrier, Event, current_thread
from types import ModuleType, SimpleNamespace

import pytest

from afd_plugin.model_executor.models.npu.v41_threads import V41StageThreads
from tests.unit.fakes.async_ffn import load_host_module

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")


class _GraphMode(Enum):
    NONE = 0
    FULL = 1


@pytest.fixture
def pa_pair():
    workers = V41StageThreads(timeout_s=5)
    ready = Barrier(3, timeout=5)

    def park(forward):
        # Match vLLM's parent/children barrier and cyclic CPU handoff.
        events = (Event(), Event())
        contexts = [
            SimpleNamespace(
                id=i,
                ready_barrier=ready,
                cpu_wait_event=events[i],
                cpu_signal_event=events[1 - i],
            )
            for i in range(2)
        ]
        return workers.park(contexts, forward, (0, 1))

    try:
        yield workers, park
    finally:
        workers.close()


def test_pa_reuses_stage_threads_with_fresh_contexts(pa_pair):
    workers, park = pa_pair
    marker = ContextVar("stage", default=None)

    def stage(ctx, value):
        ctx.ready_barrier.wait()
        assert ctx.cpu_wait_event.wait(timeout=5)
        assert marker.get() is None
        marker.set(value)
        ctx.cpu_signal_event.set()
        return current_thread(), value

    first = park(stage)()
    second = park(stage)()
    assert [value for _, value in second] == [0, 1]
    assert first[0][0] is not first[1][0]
    assert second == first
    workers.close()
    assert all(not thread.is_alive() for thread, _ in first)


def test_pa_stop_cancels_a_parked_pair_from_another_thread(pa_pair):
    workers, park = pa_pair
    ran = Event()

    def stage(ctx, _):
        ctx.ready_barrier.wait()
        assert ctx.cpu_wait_event.wait(timeout=5)
        if not workers.cancelled:
            ran.set()
        ctx.cpu_signal_event.set()

    pending = park(stage)
    with ThreadPoolExecutor(max_workers=1) as manager:
        manager.submit(workers.stop, pending).result(timeout=5)
    assert not ran.is_set()
    with pytest.raises(RuntimeError, match="cannot be reused"):
        park(stage)


def test_pa_device_setup_failure_reaches_parent_instead_of_broken_barrier(pa_pair):
    _, park = pa_pair

    def stage(ctx, index):
        if index == 1:
            raise ValueError("stage 1 failed to select its device")
        ctx.ready_barrier.wait()

    with pytest.raises(ValueError, match="stage 1 failed to select its device"):
        park(stage)
    with pytest.raises(RuntimeError, match="cannot be reused"):
        park(stage)


@pytest.mark.parametrize("fault", ["timeout", "peer_error"])
def test_pa_stalled_stage_exits_worker_before_resource_teardown(fault):
    # Run the fatal path in a child. Only the test harness may time out the
    # process. A raised exception alone would unwind live device resources.
    script = """
import sys
from threading import Barrier, Event
from types import SimpleNamespace

from afd_plugin.model_executor.models.npu.v41_threads import V41StageThreads

ready = Barrier(3, timeout=5)
events = (Event(), Event())
contexts = [
    SimpleNamespace(id=i, ready_barrier=ready, cpu_wait_event=events[i],
                    cpu_signal_event=events[1-i])
    for i in (0, 1)
]
workers = V41StageThreads(timeout_s=1)
started = Event()

def stage(ctx, index):
    ready.wait()
    if index == 1:
        started.set()
        Event().wait()  # Outside the host handoff, so waking the peer cannot help.
    started.wait()
    if sys.argv[1] == "peer_error":
        raise ValueError("stage failed")

with workers.lifecycle:
    finish = workers.park(contexts, stage, (0, 1))
    try:
        finish()
    finally:
        print("resource teardown", flush=True)
"""
    worker = subprocess.run(
        [sys.executable, "-c", script, fault],
        cwd=Path(__file__).resolve().parents[5],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert worker.returncode == 70, worker.stderr
    assert "resource teardown" not in worker.stdout


class _DSAMetadata(SimpleNamespace):
    pass


class _RopeProxy:
    def __init__(self, data, is_cos=True):
        self._data = data
        self.idx = 0 if is_cos else 1

    def __getitem__(self, _layer):
        return self._data["rope"]["default"][self.idx]


def _rope(positions, use_cache=False):
    values = positions.float().reshape(-1, 1, 1, 1).clone()
    data = {"rope": {"default": (values, values + 1000)}}
    return _RopeProxy(data), _RopeProxy(data, is_cos=False)


class _DSAGroup:
    def __init__(self, ratio):
        self.ratio = ratio
        self.compressor_buffers = tuple(torch.empty(16) for _ in range(3))

    def build(self, values, full_graph):
        # Ascend dsa_v1.py uses physical rows in FULL;
        # eager uses actual tokens, including the min() bound for tiny batches.
        tokens = (
            values["num_input_tokens"] if full_graph else values["num_actual_tokens"]
        )
        rows = min(tokens, tokens // self.ratio + values["num_reqs"])
        cos, sin = _rope(values["positions"][:tokens])
        table = values["block_tables"][0]
        table[values["num_actual_reqs"] :].zero_()
        for buffer in self.compressor_buffers:
            buffer[:rows].copy_(values["positions"][:rows])
        return _DSAMetadata(
            req_metadata=SimpleNamespace(
                num_compressed_tokens=rows,
                compressor_metadata=tuple(
                    buffer[:rows] for buffer in self.compressor_buffers
                ),
                block_table=table[: values["num_reqs"]],
                cos=cos,
                sin=sin,
                is_prefilling=values["is_prefilling"],
                query_start_loc=values["query_start_loc_gpu"],
                seq_lens=values["seq_lens"],
                seq_lens_np=values["seq_lens_np"],
                num_actual_reqs=values["num_actual_reqs"],
            )
        )


def _build_metadata(*, full_graph_mode=False, for_cudagraph_capture=False, **values):
    group = values["attn_groups"][0][0]
    # Ascend attn_utils.py also enables the padded contract at capture.
    metadata = group.build(values, full_graph_mode or for_cudagraph_capture)
    return {"layer": metadata}


class _NativeUBatchRunner:
    model_state: SimpleNamespace
    stage_attn_groups: list[list[list[_DSAGroup]]]
    kv_cache_config: object

    def prepare(self, batch, tables, slots, batch_desc, dp_sync_state, for_capture):
        self.last_dp_sync_state = dp_sync_state
        return self.model_state.prepare_attn(
            batch,
            batch_desc.cg_mode,
            tables,
            slots,
            self.stage_attn_groups[0],
            self.kv_cache_config,
            for_capture=for_capture,
        )


@pytest.fixture
def runtime(monkeypatch):
    def stub(name, **attributes):
        parent, _, field = name.rpartition(".")
        if parent and parent not in sys.modules:
            stub(parent)
        module = ModuleType(name)
        module.__path__ = []
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
        if parent:
            monkeypatch.setattr(sys.modules[parent], field, module, raising=False)
        return module

    # Unused runtime entry points stay inert; no device or graph is simulated.
    for name, exports in {
        "vllm.v1.kv_cache_interface": "KVCacheConfig",
        "vllm.v1.worker.gpu.cudagraph_utils": "BatchExecutionDescriptor",
        "vllm.v1.worker.gpu.dp_utils": "DPSyncState",
        "vllm.v1.worker.gpu.input_batch": "InputBatch",
        "vllm.v1.worker.gpu.model_states.interface": "ModelState",
        "vllm.v1.worker.ubatch_utils": "UBatchSlices",
        "vllm.v1.worker.utils": "AttentionGroup",
        "vllm_ascend.worker.v2.aclgraph_utils": "ModelAclGraphManager",
    }.items():
        stub(name, **dict.fromkeys(exports.split(), object))
    stub(
        "vllm.config",
        CUDAGraphMode=_GraphMode,
        VllmConfig=object,
        set_current_vllm_config=nullcontext,
    )
    stub("vllm.platforms", current_platform=object())
    forward_context = stub(
        "vllm.forward_context",
        ForwardContext=object,
        override_forward_context=nullcontext,
        _forward_context=None,
    )
    stub(
        "vllm.v1.worker.ubatching",
        dbo_current_ubatch_id=lambda: 0,
        forward_context=forward_context,
    )
    stub("vllm.v1.worker.dp_utils", skip_dp_coordination=nullcontext)
    stub("vllm.v1.worker.workspace", use_workspace_lane=nullcontext)
    stub(
        "vllm.v1.worker.gpu.ubatch_utils",
        UBatchRunner=_NativeUBatchRunner,
        UBatchState=object,
    )
    stub("vllm_ascend.worker.v2.input_batch", AscendInputBatch=object)
    stub(
        "vllm_ascend.worker.v2.attn_utils",
        build_attn_metadata=_build_metadata,
        build_attn_state=lambda *args: "eager",
    )
    stub(
        "vllm_ascend.ascend_forward_context",
        get_mrv2_in_profile_run=lambda: False,
        override_mrv2_in_profile_run=nullcontext,
    )
    stub("afd_plugin.compat.npu.runtime_config", uses_async_cam_dbo=lambda _: False)
    stub(
        "vllm_ascend.compilation.updatable_graph",
        _ACTIVE_GRAPH=ContextVar("capture_graph", default=None),
        UpdatableGraph=object,
    )
    stub(
        "afd_plugin.compat.patches.npu.mrv2_ubatching",
        **dict.fromkeys(
            (
                "use_async_cam_child_dp_metadata",
                "use_npu_input_batch_slicing",
                "use_npu_ubatch_contexts",
            ),
            nullcontext,
        ),
    )
    stub(
        "vllm.v1.attention.backend",
        AttentionMetadata=object,
        AttentionMetadataBuilder=object,
    )
    stub(
        "vllm_ascend.attention.dsa_v1",
        AscendDSAMetadata=_DSAMetadata,
        AscendDSAMetadataBuilder=object,
    )
    # V4.1 has its own metadata type. Keep the V4 fixture on the V4 branch.
    stub("vllm_ascend.attention.dsa_v41", AscendDSAV41Metadata=type("DSAV41", (), {}))
    stub(
        "vllm_ascend.attention.sfa_v1",
        AscendSFAMetadata=type("SFA", (), {}),
        AscendSFAMetadataBuilder=object,
    )
    stub("vllm_ascend.attention.mla_v1", AscendMLAMetadata=type("MLA", (), {}))
    stub("vllm_ascend.attention.utils", AscendCommonAttentionMetadata=object)
    stub(
        "vllm_ascend.ops.rope_dsv4", RopeDataProxy=_RopeProxy, get_cos_and_sin_dsa=_rope
    )
    load_host_module(monkeypatch, "afd_plugin.v1.worker.npu.attention_metadata")
    load_host_module(monkeypatch, "afd_plugin.v1.worker.npu.mla_graph")
    module = load_host_module(monkeypatch, "afd_plugin.v1.worker.npu.ubatch_runner")
    return module


@pytest.fixture
def runner(runtime):
    value = object.__new__(runtime.NPUUBatchRunner)
    value.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16)
    )
    value.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=1, decode_context_parallel_size=1
    )
    value.model_state = SimpleNamespace(max_model_len=128)
    value.kv_cache_config = object()
    value.stage_attn_groups = [[[_DSAGroup(4)]], [[_DSAGroup(4)]]]
    value.ubatch_seq_lens = [torch.zeros(4), torch.zeros(4)]
    value.ubatch_query_start_loc = [torch.zeros(5), torch.zeros(5)]
    value._varlen_prefill_graphs = False
    value._shares_mla_block_tables = False
    value._stage_block_tables = [None, None]
    value._stage_rope_buffers = [{}, {}]
    return value


@pytest.mark.parametrize("fail_child", [False, True])
def test_parked_children_see_the_parent_capture_graph(
    runtime, runner, monkeypatch, fail_child
):  # long-test: verifies ContextVar scope across real parked threads
    graph = SimpleNamespace(register_task=lambda *_: None)
    original_register_task = graph.register_task
    ready = Barrier(3)
    release = Event()
    active_graph = runtime._ACTIVE_GRAPH

    def model():
        observed_graph = active_graph.get()
        if fail_child:
            assert observed_graph is graph
            raise RuntimeError("child failed")
        return observed_graph

    def begin_native(self, forward, *_args):
        def child():
            ready.wait(timeout=5)
            assert release.wait(timeout=5)
            try:
                return forward()
            finally:
                assert active_graph.get() is None

        children = [pool.submit(child) for _ in range(2)]
        ready.wait(timeout=5)

        def finish():
            release.set()
            _, pending = wait(children, timeout=5)
            assert not pending
            return [future.result() for future in children]

        return finish

    monkeypatch.setattr(
        _NativeUBatchRunner, "begin_capturable_run", begin_native, raising=False
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        finish = runner.begin_capturable_run(model, {}, None, for_capture=True)
        token = active_graph.set(graph)
        try:
            if fail_child:
                with pytest.raises(RuntimeError, match="child failed"):
                    finish()
            else:
                assert finish() == [graph, graph]
            assert active_graph.get() is graph
            assert graph.register_task is original_register_task
        finally:
            active_graph.reset(token)


def _batch(
    actual,
    padded,
    *,
    offset=0,
    is_prefilling=(False, False),
    prefill_runs_as_decode=(False, False),
):
    return SimpleNamespace(
        num_reqs=1 if actual else 0,
        num_reqs_after_padding=min(2, padded),
        num_tokens=actual,
        num_tokens_after_padding=padded,
        query_start_loc=torch.tensor([0, actual, actual]),
        query_start_loc_np=np.array([0, actual, actual]),
        num_scheduled_tokens=np.array([actual]),
        seq_lens=torch.tensor([actual, 0]),
        seq_lens_np=np.array([actual, 0]),
        seq_lens_cpu_upper_bound=torch.tensor([actual, 0]),
        positions=torch.arange(padded) + offset,
        attn_state="decode",
        is_prefilling_np=np.array(is_prefilling),
        prefill_runs_as_decode_np=np.array(prefill_runs_as_decode),
    )


def _uniform_decode_batch(num_reqs, *, offset=0):
    """Build a legal uniform decode input with one token per request."""
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs,
        num_tokens=num_reqs,
        num_tokens_after_padding=num_reqs,
        query_start_loc=torch.arange(num_reqs + 1),
        query_start_loc_np=np.arange(num_reqs + 1),
        num_scheduled_tokens=np.ones(num_reqs, dtype=np.int64),
        seq_lens=torch.ones(num_reqs, dtype=torch.int64),
        seq_lens_np=np.ones(num_reqs, dtype=np.int64),
        seq_lens_cpu_upper_bound=torch.ones(num_reqs, dtype=torch.int64),
        positions=torch.arange(num_reqs) + offset,
        attn_state="decode",
        is_prefilling_np=np.zeros(num_reqs, dtype=np.bool_),
        prefill_runs_as_decode_np=np.zeros(num_reqs, dtype=np.bool_),
    )


def _prepare(runner, batch, mode, *, stage=0, capture=False, table=None):
    if table is None:
        table = torch.tensor([[11, 12], [13, 14]], dtype=torch.int32)
    if runner._varlen_prefill_graphs:
        # Native slicing populates these persistent buffers before prepare_attn.
        n = batch.num_reqs_after_padding
        runner.ubatch_seq_lens[stage][:n].copy_(batch.seq_lens)
        runner.ubatch_query_start_loc[stage][: n + 1].copy_(batch.query_start_loc)
    return runner._prepare_attn(
        batch,
        mode,
        (table,),
        torch.arange(batch.num_tokens_after_padding)[None, :],
        runner.stage_attn_groups[stage],
        runner.kv_cache_config,
        for_capture=capture,
        ubatch_idx=stage,
    )["layer"].req_metadata


@pytest.mark.parametrize("actual", [0, 1, 5])
@pytest.mark.parametrize("capture", [False, True], ids=["replay", "capture"])
def test_pa_full_metadata_pads_each_child_to_request_capacity(runner, actual, capture):
    runner._varlen_prefill_graphs = True
    runner._capture_uniform_token_count = None
    batch = _batch(actual, 8)
    result = _prepare(runner, batch, _GraphMode.FULL, capture=capture)

    assert result.block_table.shape[0] == 4
    assert result.query_start_loc.tolist() == [0, actual, actual, 8, 8]
    assert result.seq_lens.tolist() == [actual, 0, 0, 0]
    assert result.seq_lens_np.tolist() == [actual, 0, 0, 0]
    assert result.num_actual_reqs == (1 if actual else 0)
    assert not result.block_table[result.num_actual_reqs :].any()
    assert result.is_prefilling.shape[0] == 4


@pytest.mark.parametrize("num_reqs", [1, 2])
@pytest.mark.parametrize("capture", [False, True], ids=["replay", "capture"])
def test_pa_full_decode_twin_keeps_original_metadata_capacity(
    runner, num_reqs, capture
):
    runner._varlen_prefill_graphs = True
    runner._capture_uniform_token_count = 1
    batch = _uniform_decode_batch(num_reqs)
    result = _prepare(runner, batch, _GraphMode.FULL, capture=capture)

    assert result.block_table.shape[0] == num_reqs
    assert result.query_start_loc.tolist() == list(range(num_reqs + 1))
    assert result.seq_lens.tolist() == [1] * num_reqs
    assert result.seq_lens_np.tolist() == [1] * num_reqs
    assert result.num_actual_reqs == num_reqs
    assert result.is_prefilling.shape[0] == num_reqs


@pytest.mark.parametrize("capture", [False, True], ids=["replay", "capture"])
@pytest.mark.parametrize(
    ("actual", "padded", "ratio", "rows"),
    [
        (1, 1, 4, 1),
        (1, 2, 4, 2),
        (3, 5, 4, 3),
        (3, 7, 128, 2),
    ],
)
def test_full_metadata_covers_small_and_nondivisible_padded_rows(
    runner, capture, actual, padded, ratio, rows
):
    runner.stage_attn_groups[0][0][0] = _DSAGroup(ratio)
    batch = _batch(actual, padded)
    metadata = _prepare(runner, batch, _GraphMode.FULL, capture=capture)

    assert metadata.num_compressed_tokens == rows
    assert metadata.compressor_metadata[0].shape == (rows,)
    torch.testing.assert_close(metadata.cos["layer"].flatten(), batch.positions.float())
    torch.testing.assert_close(
        metadata.sin["layer"].flatten(), batch.positions.float() + 1000
    )


@pytest.mark.parametrize(
    ("actual", "padded", "rows"), [(1, 2, 1), (3, 5, 1), (5, 7, 2)]
)
def test_eager_metadata_keeps_actual_rows(runner, actual, padded, rows):
    batch = _batch(actual, padded)
    metadata = _prepare(runner, batch, _GraphMode.NONE)

    assert metadata.num_compressed_tokens == rows
    assert metadata.compressor_metadata[0].shape == (rows,)
    torch.testing.assert_close(
        metadata.cos["layer"].flatten(), batch.positions[:actual].float()
    )


@pytest.mark.parametrize(
    ("raw_prefill", "runs_as_decode", "expected"),
    [
        ((True, True), (True, False), (False, False)),
        ((True, True), (False, False), (True, False)),
    ],
)
def test_full_metadata_effective_prefill_mask_covers_padded_slots(
    runner, raw_prefill, runs_as_decode, expected
):
    runner.stage_attn_groups[0][0][0] = _DSAGroup(4)
    batch = _batch(
        1,
        2,
        is_prefilling=raw_prefill,
        prefill_runs_as_decode=runs_as_decode,
    )

    metadata = _prepare(runner, batch, _GraphMode.FULL)

    assert metadata.is_prefilling.tolist() == list(expected)


def test_full_stage_storage_stays_isolated_and_replay_updates_captured_views(runner):
    source = torch.tensor([[11, 12], [13, 14]], dtype=torch.int32)
    captured = [
        _prepare(
            runner,
            _batch(3, 5, offset=stage * 20),
            _GraphMode.FULL,
            stage=stage,
            capture=True,
            table=source,
        )
        for stage in range(2)
    ]
    pointers = [metadata.cos["layer"].data_ptr() for metadata in captured]
    assert pointers[0] != pointers[1]
    assert captured[0].block_table.data_ptr() != captured[1].block_table.data_ptr()
    assert (
        captured[0].compressor_metadata[0].data_ptr()
        != captured[1].compressor_metadata[0].data_ptr()
    )
    second_before = captured[1].cos["layer"].clone()
    live_table = torch.tensor([[41, 42], [43, 44]], dtype=torch.int32)

    replay = _prepare(
        runner, _batch(4, 5, offset=10), _GraphMode.FULL, table=live_table
    )

    assert replay.cos["layer"].data_ptr() == pointers[0]
    assert replay.block_table.data_ptr() == captured[0].block_table.data_ptr()
    torch.testing.assert_close(
        captured[0].cos["layer"].flatten(), torch.arange(10, 15).float()
    )
    torch.testing.assert_close(captured[1].cos["layer"], second_before)
    torch.testing.assert_close(
        captured[0].block_table, torch.tensor([[41, 42], [0, 0]], dtype=torch.int32)
    )
    torch.testing.assert_close(
        source, torch.tensor([[11, 12], [13, 14]], dtype=torch.int32)
    )
    torch.testing.assert_close(
        live_table, torch.tensor([[41, 42], [43, 44]], dtype=torch.int32)
    )


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("existing_override", [False, True])
def test_prepare_restores_native_metadata_factory(
    runner, monkeypatch, fail, existing_override
):
    def original(*_args, **_kwargs):
        return None

    if existing_override:
        runner.model_state.prepare_attn = original
    if fail:

        def failed_prepare(*args, **kwargs):
            raise RuntimeError("native preparation failed")

        monkeypatch.setattr(_NativeUBatchRunner, "prepare", failed_prepare)
    batch = _batch(3, 5)
    table = torch.tensor([[11, 12], [13, 14]], dtype=torch.int32)
    slots = torch.arange(5)[None, :]
    batch_desc = SimpleNamespace(cg_mode=_GraphMode.FULL, uniform_token_count=None)
    dp_sync_state = object()

    if fail:
        with pytest.raises(RuntimeError, match="native preparation failed"):
            runner.prepare(batch, (table,), slots, batch_desc, dp_sync_state)
    else:
        result = runner.prepare(batch, (table,), slots, batch_desc, dp_sync_state)
        assert result["layer"].req_metadata.num_compressed_tokens == 3
        assert runner.last_dp_sync_state is dp_sync_state
    if existing_override:
        assert runner.model_state.prepare_attn is original
    else:
        assert "prepare_attn" not in vars(runner.model_state)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("existing_override", [False, True])
def test_prepare_restores_native_metadata_factory_with_uniform_decode(
    runner, monkeypatch, fail, existing_override
):
    def original(*_args, **_kwargs):
        return None

    if existing_override:
        runner.model_state.prepare_attn = original
    if fail:

        def failed_prepare(*args, **kwargs):
            raise RuntimeError("native preparation failed")

        monkeypatch.setattr(_NativeUBatchRunner, "prepare", failed_prepare)
    batch = _uniform_decode_batch(1)
    table = torch.tensor([[11, 12], [13, 14]], dtype=torch.int32)
    slots = torch.arange(1)[None, :]
    batch_desc = SimpleNamespace(cg_mode=_GraphMode.FULL, uniform_token_count=1)
    dp_sync_state = object()

    if fail:
        with pytest.raises(RuntimeError, match="native preparation failed"):
            runner.prepare(batch, (table,), slots, batch_desc, dp_sync_state)
    else:
        result = runner.prepare(batch, (table,), slots, batch_desc, dp_sync_state)
        assert result["layer"].req_metadata.num_compressed_tokens == 1
        assert runner.last_dp_sync_state is dp_sync_state
    if existing_override:
        assert runner.model_state.prepare_attn is original
    else:
        assert "prepare_attn" not in vars(runner.model_state)
