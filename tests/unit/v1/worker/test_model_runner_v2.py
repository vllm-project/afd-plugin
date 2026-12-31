# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Unit tests for AFD CUDA GPU ModelRunnerV2 support."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import MethodType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.config import CUDAGraphMode  # noqa: E402
from vllm.forward_context import (  # noqa: E402
    BatchDescriptor,
    ForwardContext,
    override_forward_context,
)
from vllm.v1.worker.gpu import cudagraph_utils, dp_utils  # noqa: E402
from vllm.v1.worker.gpu import model_runner as native_v2  # noqa: E402
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers  # noqa: E402
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.gemma4.config import (  # noqa: E402
    Gemma4MTPSpeculatorConfig,
)
from vllm.v1.worker.gpu.ubatch_utils import UBatchState  # noqa: E402
from vllm.v1.worker.ubatch_utils import UBatchSlice  # noqa: E402

from afd_plugin import forward_context as afd_forward_context  # noqa: E402
from afd_plugin.compat.patches import gpu_gemma4_mtp  # noqa: E402
from afd_plugin.config import AFDConfig, parse_afd_config  # noqa: E402
from afd_plugin.v1.worker import (  # noqa: E402
    attention_model_runner_v2 as v2_runner_module,
)
from afd_plugin.v1.worker import (  # noqa: E402
    attention_worker,
    ffn_worker,
)
from afd_plugin.v1.worker.attention_model_runner_v2 import (  # noqa: E402
    AFDAttentionModelRunnerV2,
)
from afd_plugin.v1.worker.ffn_worker import AFDFFNWorker  # noqa: E402
from tests.unit.fakes.deepseek_v4 import WorkspaceCase  # noqa: E402
from tests.unit.fakes.profiler import StepProfiler as _StepProfiler  # noqa: E402
from tests.unit.fakes.ubatching import (  # noqa: E402
    AttentionMetadataState,
    NPUAttentionMetadataState,
    PreparedNPUUBatchRunner,
    PreparedUBatchRunner,
)
from tests.unit.fakes.vllm_config import (  # noqa: E402
    mrv2_vllm_config,
    v41_speculative_config,
)

TEST_MODEL_MAX_LEN = 163840
TEST_HIDDEN_SIZE = 2048
TEST_CUDAGRAPH_CAPTURE_SIZE = 8


class _RecordingConnector:
    def __init__(self, events: list[str]):
        self.events = events
        self.control_plane = self
        self.closed = False

    def update_state_from_dp_metadata(self, payload):
        self.events.append("control_update")
        self.last_payload = payload

    def send_dp_metadata_list(self, payload):
        self.events.append("control_send")
        self.last_payload = payload

    def send_attn_output(self, hidden_states, context, **kwargs):
        self.events.append("data")
        self.last_attn_output = hidden_states

    def close(self):
        self.closed = True
        self.events.append("close")


class _RunnerRecorder:
    def __init__(self, vllm_config, device, *, afd_cudagraph_policy=None):
        self.model_config = vllm_config.model_config
        self.device = device


class _NativeRunnerSentinel:
    def __init__(self, vllm_config, device):
        self.model_config = vllm_config.model_config
        self.device = device


def _v2_config(**kwargs):
    kwargs.setdefault("cudagraph_mode", CUDAGraphMode.NONE)
    return mrv2_vllm_config(dtype=torch.bfloat16, **kwargs)


def _runner_for_metadata(
    events: list[str],
    *,
    data_parallel_size: int = 1,
    data_parallel_rank: int = 0,
):
    runner = object.__new__(AFDAttentionModelRunnerV2)
    runner.device = torch.device("cpu")
    runner.vllm_config = _v2_config(
        num_attention_ranks=data_parallel_size,
        num_ffn_ranks=data_parallel_size,
        data_parallel_size=data_parallel_size,
    )
    runner.vllm_config.parallel_config.data_parallel_rank = data_parallel_rank
    runner.connector = _RecordingConnector(events)
    runner._is_warmup = False
    runner._afd_is_graph_capturing = False
    runner._afd_is_graph_replaying = False
    runner._afd_pending_metadata = None
    runner._afd_suppress_metadata_send = False
    runner._afd_transaction_counter = 0
    runner.ubatch_runner = None
    runner.prof = _StepProfiler()
    runner.cudagraph_manager = SimpleNamespace(run_fullgraph=lambda _desc: None)
    # vLLM 0.34 wraps _dummy_run with step_eplb_after, which reads self.eplb;
    # the native __init__ owns that controller and this factory never runs it.
    runner.eplb = SimpleNamespace(suppress=nullcontext, step=lambda **_: None)
    return runner


def _scheduler_output(num_tokens: int):
    return SimpleNamespace(total_num_scheduled_tokens=num_tokens)


def _batch_desc(mode):
    """vLLM 0.34 hands prepare a descriptor instead of the graph mode."""

    return SimpleNamespace(cg_mode=mode)


def _no_graph_model_manager():
    manager = object.__new__(cudagraph_utils.ModelCudaGraphManager)
    manager._graphs_captured = False
    manager._candidates = {}
    manager._lora_dispatch_map = {}
    manager._max_lora_case = 0
    return manager


def _fake_worker_init(worker):
    worker.device = torch.device("cpu")
    # A second native consumer must remain native during AFD initialization.
    assert type(_construct_like_native_worker(worker)) is _NativeRunnerSentinel
    worker.model_runner = worker._make_model_runner()


def _construct_like_native_worker(worker):
    return attention_worker.Worker._make_model_runner(worker)


def _prepare_worker(worker_cls, config):
    worker = object.__new__(worker_cls)
    worker.rank = 0
    worker.local_rank = 0
    worker.vllm_config = config
    worker.model_config = config.model_config
    worker.device_config = SimpleNamespace(device_type="cuda")
    return worker


def test_v2_fullgraph_replay_hooks_on_two_managers_do_not_interfere():
    first_events: list[str] = []
    second_events: list[str] = []
    first = _runner_for_metadata(first_events)
    second = _runner_for_metadata(second_events)
    descriptor = SimpleNamespace(num_tokens=8, num_ubatches=1)

    def first_replay(_self, _desc):
        first_events.append("native_replay")

    def second_replay(_self, _desc):
        second_events.append("native_replay")

    first.cudagraph_manager.run_fullgraph = MethodType(
        first_replay, first.cudagraph_manager
    )
    second.cudagraph_manager.run_fullgraph = MethodType(
        second_replay, second.cudagraph_manager
    )

    with v2_runner_module._use_afd_fullgraph_replay_hook(first, 3):
        with v2_runner_module._use_afd_fullgraph_replay_hook(second, 5):
            first.cudagraph_manager.run_fullgraph(descriptor)
            second.cudagraph_manager.run_fullgraph(descriptor)
        # Leaving the second scope restores native behavior while the first
        # still publishes its own pre-replay control message.
        second.cudagraph_manager.run_fullgraph(descriptor)
        first.cudagraph_manager.run_fullgraph(descriptor)

    assert first_events == ["control_update", "control_send", "native_replay"] * 2
    assert second_events == [
        "control_update",
        "control_send",
        "native_replay",
        "native_replay",
    ]
    first_events.clear()
    second_events.clear()
    first.cudagraph_manager.run_fullgraph(descriptor)
    second.cudagraph_manager.run_fullgraph(descriptor)
    assert first_events == second_events == ["native_replay"]


def _capture_descriptor(num_reqs: int, num_tokens: int, num_ubatches: int = 1):
    return SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL,
        num_ubatches=num_ubatches,
        num_reqs=num_reqs,
        num_tokens=num_tokens,
    )


@pytest.mark.parametrize(
    "real_tokens, stage_rows, expected",
    [(7, None, [4, 3]), (3, None, [3, 0]), (4, [1, 3], [1, 3])],
)
def test_mrv2_stage_sidecars_preserve_native_slices_and_isolate_mutation(
    real_tokens, stage_rows, expected
):
    runner = _runner_for_metadata([])
    # The second request straddles the token boundary, as in native MRV2.
    slices = [
        UBatchSlice(slice(0, 2), slice(0, 4)),
        UBatchSlice(slice(1, 3), slice(4, 8)),
    ]
    native_attention_metadata = [{"layer": object()} for _ in slices]
    native_slot_mappings = [object() for _ in slices]
    contexts = [
        SimpleNamespace(
            additional_kwargs={"platform_key": f"stage-{stage_idx}"},
            attn_metadata=native_attention_metadata[stage_idx],
            slot_mapping=native_slot_mappings[stage_idx],
        )
        for stage_idx in range(len(slices))
    ]
    if stage_rows is not None:
        for context, count in zip(contexts, stage_rows, strict=True):
            context.additional_kwargs["afd_valid_rows"] = count
    runner.install_mrv2_ubatch_metadata(slices, contexts, real_tokens)
    stages = [c.additional_kwargs["afd_metadata"] for c in contexts]
    assert [m.stage_idx for m in stages] == [0, 1]
    assert [m.tokens_start_loc for m in stages] == [[0], [4]]
    assert [m.requests_start_loc for m in stages] == [[0], [1]]
    assert [m.tokens_lens for m in stages] == [[4], [4]]
    assert [m.tokens_unpadded_lens for m in stages] == [[n] for n in expected]
    assert all(m.num_stages == 2 for m in stages)
    assert stages[0].transaction_id == stages[1].transaction_id
    assert all(m.connector is runner.connector for m in stages)
    for stage_idx, context in enumerate(contexts):
        assert context.attn_metadata is native_attention_metadata[stage_idx]
        assert context.slot_mapping is native_slot_mappings[stage_idx]
        assert context.additional_kwargs["platform_key"] == f"stage-{stage_idx}"
    stages[0].tokens_lens[0] = 99
    assert stages[1].tokens_lens == [4]


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("dp_size", [1, 2])
def test_mrv2_prepare_sends_one_complete_payload_and_restores_instance(graph, dp_size):
    events: list[str] = []
    runner = _runner_for_metadata(events, data_parallel_size=dp_size)
    slices = [
        UBatchSlice(slice(0, 2), slice(0, 4)),
        UBatchSlice(slice(2, 4), slice(4, 8)),
    ]
    contexts = [SimpleNamespace(additional_kwargs={}) for _ in slices]
    prepared = UBatchState(slices, contexts)
    calls = []

    class NativeUBatch:
        def prepare(self, *args):
            calls.append(args)
            return prepared

    runner.ubatch_runner = NativeUBatch()
    batch = SimpleNamespace(num_tokens=5, num_tokens_after_padding=8, num_reqs=4)
    mode = CUDAGraphMode.FULL if graph else CUDAGraphMode.NONE
    # vLLM 0.34 passes the descriptor instead of the graph mode and carries a
    # DP sync state before for_capture; the AFD seam keeps that order.
    batch_desc = SimpleNamespace(cg_mode=mode, num_tokens=8, num_reqs=4)
    sync_state = object()
    with v2_runner_module._use_afd_ubatch_preparation(runner):
        assert (
            runner.ubatch_runner.prepare(batch, (), None, batch_desc, sync_state)
            is prepared
        )
        if graph:
            with v2_runner_module._use_afd_fullgraph_replay_hook(runner, 5):
                runner.cudagraph_manager.run_fullgraph(_capture_descriptor(4, 8, 2))
    assert "prepare" not in vars(runner.ubatch_runner)
    assert calls == [(batch, (), None, batch_desc, sync_state, False)]
    assert events == ["control_update", "control_send"]
    payload = runner.connector.last_payload
    assert payload.is_graph_replaying is graph
    assert list(payload.dp_metadata_list) == [0, 1]
    assert [
        m.num_tokens_across_dp_cpu.tolist() for m in payload.dp_metadata_list.values()
    ] == [[4] * dp_size, [4] * dp_size]


def test_mrv2_capture_tracker_distinguishes_equal_size_stage_layouts():
    tracker = v2_runner_module._AFDCaptureEventTracker(
        [_capture_descriptor(4, 8), _capture_descriptor(4, 8, 2)]
    )
    assert tracker.consume(4, 8)[1] is True
    assert tracker.consume(4, 8)[1] is False
    assert tracker.consume(4, 8, 2)[1] is True
    assert tracker.consume(4, 8, 2)[1] is False
    tracker.assert_complete()
    wrong = v2_runner_module._AFDCaptureEventTracker([_capture_descriptor(4, 8, 2)])
    with pytest.raises(RuntimeError, match="descriptor/order drift"):
        wrong.consume(4, 8)


@pytest.mark.parametrize("fail_control", [False, True])
@pytest.mark.parametrize("dp_size", [1, 2])
def test_mrv2_ubatch_capture_events_and_exception_restore(fail_control, dp_size):
    events: list[str] = []
    runner = _runner_for_metadata(events, data_parallel_size=dp_size)
    slices = [
        UBatchSlice(slice(0, 2), slice(0, 4)),
        UBatchSlice(slice(2, 4), slice(4, 8)),
    ]
    batch = SimpleNamespace(num_tokens=8, num_tokens_after_padding=8, num_reqs=4)
    payloads = []

    class CaptureConnector(_RecordingConnector):
        def send_dp_metadata_list(self, payload):
            payloads.append(payload)
            if fail_control:
                raise RuntimeError("control failed")
            super().send_dp_metadata_list(payload)

    def native_prepare(*args):
        return UBatchState(
            slices, [SimpleNamespace(additional_kwargs={}) for _ in slices]
        )

    runner.connector = CaptureConnector(events)
    runner.ubatch_runner = SimpleNamespace(prepare=native_prepare)
    tracker = v2_runner_module._AFDCaptureEventTracker([_capture_descriptor(4, 8, 2)])

    def capture():
        with v2_runner_module._use_afd_ubatch_preparation(runner, tracker):
            for _ in (True, False):
                runner.ubatch_runner.prepare(
                    batch, (), None, _batch_desc(CUDAGraphMode.FULL), None, True
                )

    if fail_control:
        with pytest.raises(RuntimeError, match="control failed"):
            capture()
    else:
        capture()
        tracker.assert_complete()
        assert [
            (p.is_warmup, p.is_graph_capturing, p.is_graph_replaying) for p in payloads
        ] == [(True, False, False), (False, True, False)]
        assert all(
            metadata.num_tokens_across_dp_cpu.tolist() == [4] * dp_size
            for payload in payloads
            for metadata in payload.dp_metadata_list.values()
        )
        assert events == ["control_update", "control_send"] * 2
    assert runner.ubatch_runner.prepare is native_prepare


def test_v2_capture_forwards_ascend_slot_mappings_buffer(monkeypatch):
    runner = _runner_for_metadata([])
    runner.device = SimpleNamespace(type="npu")
    desc = _capture_descriptor(1, TEST_CUDAGRAPH_CAPTURE_SIZE)
    tracker = v2_runner_module._AFDCaptureEventTracker([desc])
    expected_state = object()
    slot_buffer = torch.empty((1, desc.num_tokens), dtype=torch.int64)

    def native_prepare(
        num_reqs,
        num_tokens,
        model_state,
        input_buffers,
        block_tables,
        attn_groups,
        kv_cache_config,
        full_cudagraph,
        max_query_len=None,
        pcp_manager=None,
        slot_mappings_buffer=None,
    ):
        assert slot_mappings_buffer is slot_buffer
        return expected_state

    monkeypatch.setattr(cudagraph_utils, "prepare_inputs_to_capture", native_prepare)
    with v2_runner_module._use_afd_capture_input_preparation(runner, tracker):
        for _ in range(2):
            state = cudagraph_utils.prepare_inputs_to_capture(
                desc.num_reqs,
                desc.num_tokens,
                None,
                None,
                None,
                [],
                None,
                True,
                slot_mappings_buffer=slot_buffer,
            )
            assert state is expected_state
    tracker.assert_complete()


@pytest.mark.parametrize(
    ("data_parallel_size", "expected_dp_counts"),
    [
        (1, [[8], [8], [16], [16]]),
        (2, [[8, 8], [8, 8], [16, 16], [16, 16]]),
    ],
    ids=["dp1", "dp2"],
)
def test_v2_capture_publishes_two_descriptor_events_outside_graph_body(
    monkeypatch,
    data_parallel_size,
    expected_dp_counts,
):  # long-test: descriptor warmup/capture payloads must precede native graph entry
    events: list[str] = []
    runner = _runner_for_metadata(
        events,
        data_parallel_size=data_parallel_size,
    )
    descriptors = [_capture_descriptor(1, 8), _capture_descriptor(2, 16)]
    runner.cudagraph_manager = SimpleNamespace(
        _capture_descs={CUDAGraphMode.FULL: descriptors},
        _max_full_descs_to_capture=None,
    )
    in_graph_body = False
    payloads = []
    captured_metadata = []
    prepare_calls = []

    class CaptureConnector(_RecordingConnector):
        def update_state_from_dp_metadata(self, payload):
            assert not in_graph_body
            super().update_state_from_dp_metadata(payload)

        def send_dp_metadata_list(self, payload):
            assert not in_graph_body
            payloads.append(payload)
            super().send_dp_metadata_list(payload)

    runner.connector = CaptureConnector(events)

    def original_prepare(num_reqs, num_tokens, *args, **kwargs):
        prepare_calls.append((num_reqs, num_tokens))
        return f"attention-state-{len(prepare_calls)}"

    original_create = afd_forward_context.forward_context_module.create_forward_context

    def native_create_forward_context():
        return ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
            additional_kwargs={},
            ubatch_slices=None,
            dp_metadata=None,
            batch_descriptor=None,
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
        )

    def native_capture(self, *, profile_only=False):
        nonlocal in_graph_body
        for desc in descriptors:
            for _ in (True, False):
                state = cudagraph_utils.prepare_inputs_to_capture(
                    desc.num_reqs,
                    desc.num_tokens,
                    None,
                    None,
                    None,
                    [],
                    None,
                    True,
                )
                assert state == f"attention-state-{len(prepare_calls)}"
                events.append("graph_enter")
                in_graph_body = True
                context = (
                    afd_forward_context.forward_context_module.create_forward_context()
                )
                captured_metadata.append(
                    context.additional_kwargs["afd_metadata"].clone(),
                )
                in_graph_body = False
                events.append("graph_exit")
        return 23

    monkeypatch.setattr(
        cudagraph_utils,
        "prepare_inputs_to_capture",
        original_prepare,
    )
    monkeypatch.setattr(
        afd_forward_context.forward_context_module,
        "create_forward_context",
        native_create_forward_context,
    )
    monkeypatch.setattr(native_v2.GPUModelRunner, "capture_model", native_capture)

    assert AFDAttentionModelRunnerV2.capture_model(runner) == 23

    assert prepare_calls == [(1, 8), (1, 8), (2, 16), (2, 16)]
    assert [(p.is_warmup, p.is_graph_capturing) for p in payloads] == [
        (True, False),
        (False, True),
        (True, False),
        (False, True),
    ]
    assert [
        p.dp_metadata_list[0].num_tokens_across_dp_cpu.tolist() for p in payloads
    ] == expected_dp_counts
    assert [m.tokens_lens for m in captured_metadata] == [[8], [8], [16], [16]]
    assert [m.tokens_unpadded_lens for m in captured_metadata] == [
        [8],
        [8],
        [16],
        [16],
    ]
    assert events == [
        "control_update",
        "control_send",
        "graph_enter",
        "graph_exit",
        "control_update",
        "control_send",
        "graph_enter",
        "graph_exit",
        "control_update",
        "control_send",
        "graph_enter",
        "graph_exit",
        "control_update",
        "control_send",
        "graph_enter",
        "graph_exit",
    ]
    assert cudagraph_utils.prepare_inputs_to_capture is original_prepare
    assert (
        afd_forward_context.forward_context_module.create_forward_context
        is native_create_forward_context
    )
    assert native_create_forward_context is not original_create


@pytest.mark.parametrize("failure", ["prepare", "control", "forward"])
def test_v2_capture_restores_symbol_and_sidecars_on_failure(
    monkeypatch, failure
):  # long-test: three failure phases share the same native capture scope
    events: list[str] = []
    runner = _runner_for_metadata(events)
    descriptor = _capture_descriptor(1, 8)
    runner.cudagraph_manager = SimpleNamespace(
        _capture_descs={CUDAGraphMode.FULL: [descriptor]},
        _max_full_descs_to_capture=None,
    )
    previous_metadata = object()
    runner._afd_pending_metadata = previous_metadata
    runner._afd_suppress_metadata_send = False
    runner._is_warmup = False
    runner._afd_is_graph_capturing = False

    def original_prepare(*args, **kwargs):
        if failure == "prepare":
            raise RuntimeError("prepare failed")
        return "attention-state"

    if failure == "control":

        def fail_control(payload):
            raise RuntimeError("control failed")

        runner.connector.send_dp_metadata_list = fail_control

    def native_create_forward_context():
        return ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
            additional_kwargs={},
            ubatch_slices=None,
            dp_metadata=None,
            batch_descriptor=None,
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
        )

    def native_capture(self, *, profile_only=False):
        cudagraph_utils.prepare_inputs_to_capture(
            descriptor.num_reqs,
            descriptor.num_tokens,
            None,
            None,
            None,
            [],
            None,
            True,
        )
        afd_forward_context.forward_context_module.create_forward_context()
        if failure == "forward":
            raise RuntimeError("forward failed")
        return 1

    monkeypatch.setattr(
        cudagraph_utils,
        "prepare_inputs_to_capture",
        original_prepare,
    )
    monkeypatch.setattr(
        afd_forward_context.forward_context_module,
        "create_forward_context",
        native_create_forward_context,
    )
    monkeypatch.setattr(native_v2.GPUModelRunner, "capture_model", native_capture)

    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        AFDAttentionModelRunnerV2.capture_model(runner)

    assert cudagraph_utils.prepare_inputs_to_capture is original_prepare


@pytest.mark.parametrize(
    ("drift", "expected_prepare_count"),
    [
        ("descriptor", 0),
        ("missing", 3),
        ("extra", 5),
        ("order", 2),
        ("shape", 1),
    ],
)
def test_v2_capture_source_drift_fails_loud_and_restores(
    monkeypatch,
    drift,
    expected_prepare_count,
):  # long-test: each native descriptor/event mismatch must reject before replay
    runner = _runner_for_metadata([])
    descriptors = [_capture_descriptor(1, 8), _capture_descriptor(2, 16)]
    if drift == "descriptor":
        descriptors[0].cg_mode = CUDAGraphMode.PIECEWISE
    runner.cudagraph_manager = SimpleNamespace(
        _capture_descs={CUDAGraphMode.FULL: descriptors},
        _max_full_descs_to_capture=None,
    )
    calls = [(1, 8), (1, 8), (2, 16), (2, 16)]
    if drift == "missing":
        calls.pop()
    elif drift == "extra":
        calls.append((2, 16))
    elif drift == "order":
        calls[1], calls[2] = calls[2], calls[1]
    elif drift == "shape":
        calls[0] = (1, 9)
    original_calls = []

    def original_prepare(num_reqs, num_tokens, *args, **kwargs):
        original_calls.append((num_reqs, num_tokens))
        return "attention-state"

    def native_capture(self, *, profile_only=False):
        for num_reqs, num_tokens in calls:
            cudagraph_utils.prepare_inputs_to_capture(
                num_reqs,
                num_tokens,
                None,
                None,
                None,
                [],
                None,
                True,
            )
        return 1

    monkeypatch.setattr(
        cudagraph_utils,
        "prepare_inputs_to_capture",
        original_prepare,
    )
    monkeypatch.setattr(native_v2.GPUModelRunner, "capture_model", native_capture)

    with pytest.raises(RuntimeError, match="descriptor|call count|extra"):
        AFDAttentionModelRunnerV2.capture_model(runner)

    assert cudagraph_utils.prepare_inputs_to_capture is original_prepare
    assert original_calls == calls[:expected_prepare_count]


def test_v2_capture_profile_only_truncates_tracker_and_forwards_flag(monkeypatch):
    """Mirror native memory-profiling capture: the manager truncates the
    FULL descriptor list to ``_max_full_descs_to_capture`` and the AFD wrapper
    must forward ``profile_only`` while pairing exactly the captured subset."""
    events: list[str] = []
    runner = _runner_for_metadata(events)
    descriptors = [
        _capture_descriptor(1, 8),
        _capture_descriptor(2, 16),
        _capture_descriptor(3, 32),
    ]
    runner.cudagraph_manager = SimpleNamespace(
        _capture_descs={CUDAGraphMode.FULL: descriptors},
        _max_full_descs_to_capture=2,
    )
    forwarded_profile_only = []
    prepare_calls = []

    def original_prepare(num_reqs, num_tokens, *args, **kwargs):
        prepare_calls.append((num_reqs, num_tokens))
        return "attention-state"

    def native_capture(self, *, profile_only=False):
        forwarded_profile_only.append(profile_only)
        # Native capture() truncates FULL descs the same way before pairing.
        for desc in descriptors[: self.cudagraph_manager._max_full_descs_to_capture]:
            for _ in (True, False):
                cudagraph_utils.prepare_inputs_to_capture(
                    desc.num_reqs,
                    desc.num_tokens,
                    None,
                    None,
                    None,
                    [],
                    None,
                    True,
                )
        return 42

    monkeypatch.setattr(
        cudagraph_utils,
        "prepare_inputs_to_capture",
        original_prepare,
    )
    monkeypatch.setattr(native_v2.GPUModelRunner, "capture_model", native_capture)

    assert AFDAttentionModelRunnerV2.capture_model(runner, profile_only=True) == 42

    assert forwarded_profile_only == [True]
    assert prepare_calls == [(1, 8), (1, 8), (2, 16), (2, 16)]
    assert cudagraph_utils.prepare_inputs_to_capture is original_prepare


@pytest.mark.parametrize(
    ("data_parallel_rank", "real_tokens"),
    [(0, 3), (1, 1)],
    ids=["rank0-real3", "rank1-idle-real1"],
)
def test_v2_dp2_repeated_fullgraph_replay_sends_local_real_and_padded_tokens(
    monkeypatch,
    data_parallel_rank,
    real_tokens,
):  # long-test: repeated native replay consumes paired real/padded control payloads
    events: list[str] = []
    runner = _runner_for_metadata(
        events,
        data_parallel_size=2,
        data_parallel_rank=data_parallel_rank,
    )
    runner.vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_DECODE_ONLY
    )
    manager = SimpleNamespace()
    runner.cudagraph_manager = manager
    descriptor = SimpleNamespace(num_tokens=8, num_ubatches=1)
    payloads = []
    metadata_seen = []
    replay_returns: list[str] = []

    class ReplayConnector(_RecordingConnector):
        def send_dp_metadata_list(self, payload):
            payloads.append(payload)
            super().send_dp_metadata_list(payload)

    runner.connector = ReplayConnector(events)

    def native_replay(self, desc):
        metadata = runner._afd_pending_metadata
        metadata_seen.append(
            (list(metadata.tokens_lens), list(metadata.tokens_unpadded_lens)),
        )
        events.append("native_replay")
        return f"replay-{len(metadata_seen)}"

    def native_execute(self, *args, **kwargs):
        assert cudagraph_utils.CudaGraphManager.run_fullgraph is class_replay
        for _ in range(2):
            replay_returns.append(manager.run_fullgraph(descriptor))
        return "native-result"

    native_bound_replay = MethodType(native_replay, manager)
    manager.run_fullgraph = native_bound_replay
    class_replay = cudagraph_utils.CudaGraphManager.run_fullgraph
    assert cudagraph_utils.CudaGraphManager.run_fullgraph is class_replay
    monkeypatch.setattr(native_v2.GPUModelRunner, "execute_model", native_execute)

    assert (
        AFDAttentionModelRunnerV2.execute_model(
            runner,
            _scheduler_output(real_tokens),
        )
        == "native-result"
    )

    assert replay_returns == ["replay-1", "replay-2"]
    assert metadata_seen == [
        ([8], [real_tokens]),
        ([8], [real_tokens]),
    ]
    assert [(p.is_warmup, p.is_graph_capturing) for p in payloads] == [
        (False, False),
        (False, False),
    ]
    assert [
        p.dp_metadata_list[0].num_tokens_across_dp_cpu.tolist() for p in payloads
    ] == [[8, 8], [8, 8]]
    assert events == [
        "control_update",
        "control_send",
        "native_replay",
        "control_update",
        "control_send",
        "native_replay",
    ]
    assert cudagraph_utils.CudaGraphManager.run_fullgraph is class_replay
    assert manager.__dict__["run_fullgraph"] is native_bound_replay


def test_v2_dp2_zero_work_without_native_replay_sends_no_control(monkeypatch):
    events: list[str] = []
    runner = _runner_for_metadata(
        events,
        data_parallel_size=2,
        data_parallel_rank=1,
    )
    runner.vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_DECODE_ONLY
    )
    class_replay = cudagraph_utils.CudaGraphManager.run_fullgraph

    def native_execute(self, *args, **kwargs):
        return "idle-result"

    monkeypatch.setattr(native_v2.GPUModelRunner, "execute_model", native_execute)

    assert (
        AFDAttentionModelRunnerV2.execute_model(
            runner,
            _scheduler_output(0),
        )
        == "idle-result"
    )
    assert events == []
    assert cudagraph_utils.CudaGraphManager.run_fullgraph is class_replay


def test_v2_replay_exception_restores_manager_and_sidecars(monkeypatch):
    runner = _runner_for_metadata([])
    runner.vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_DECODE_ONLY
    )
    manager = SimpleNamespace()
    runner.cudagraph_manager = manager
    descriptor = SimpleNamespace(num_tokens=8, num_ubatches=1)
    previous_metadata = object()
    runner._afd_pending_metadata = previous_metadata

    def native_replay(self, desc):
        raise RuntimeError("replay failed")

    def native_execute(self, *args, **kwargs):
        return manager.run_fullgraph(descriptor)

    native_bound_replay = MethodType(native_replay, manager)
    manager.run_fullgraph = native_bound_replay
    class_replay = cudagraph_utils.CudaGraphManager.run_fullgraph
    monkeypatch.setattr(native_v2.GPUModelRunner, "execute_model", native_execute)

    with pytest.raises(RuntimeError, match="replay failed"):
        AFDAttentionModelRunnerV2.execute_model(
            runner,
            _scheduler_output(3),
        )

    assert cudagraph_utils.CudaGraphManager.run_fullgraph is class_replay
    assert manager.__dict__["run_fullgraph"] is native_bound_replay


def test_v2_graph_miss_uses_provider_once_without_replay_control(
    monkeypatch,
):  # long-test: native context creation orders one control message before data
    events: list[str] = []
    runner = _runner_for_metadata(events)
    runner.vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_DECODE_ONLY
    )

    def unexpected_replay(_desc):
        pytest.fail("graph miss must not replay a captured graph")

    monkeypatch.setattr(runner.cudagraph_manager, "run_fullgraph", unexpected_replay)
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
        dp_metadata=None,
        ubatch_slices=None,
        batch_descriptor=BatchDescriptor(num_tokens=3),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )

    def original_create_forward_context():
        return context

    def native_execute(self, *args, **kwargs):
        native_context = (
            afd_forward_context.forward_context_module.create_forward_context()
        )
        native_context.additional_kwargs["afd_metadata"].connector.send_attn_output(
            None,
            None,
        )
        return "eager-result"

    monkeypatch.setattr(
        afd_forward_context.forward_context_module,
        "create_forward_context",
        original_create_forward_context,
    )
    class_replay = cudagraph_utils.CudaGraphManager.run_fullgraph
    monkeypatch.setattr(native_v2.GPUModelRunner, "execute_model", native_execute)

    assert (
        AFDAttentionModelRunnerV2.execute_model(
            runner,
            _scheduler_output(3),
        )
        == "eager-result"
    )
    assert events == ["control_update", "control_send", "data"]
    assert cudagraph_utils.CudaGraphManager.run_fullgraph is class_replay


def test_v2_profile_before_graph_manager_uses_provider_without_replay_hook(
    monkeypatch,
):  # long-test: profile runs before graph-manager initialization
    events: list[str] = []
    runner = _runner_for_metadata(events)
    runner.vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_DECODE_ONLY
    )
    runner.cudagraph_manager = None
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
        dp_metadata=None,
        ubatch_slices=None,
        batch_descriptor=BatchDescriptor(num_tokens=7),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    forward_context_module = afd_forward_context.forward_context_module

    def original_create_forward_context():
        return context

    monkeypatch.setattr(
        forward_context_module,
        "create_forward_context",
        original_create_forward_context,
    )

    def unexpected_replay_hook(*_args, **_kwargs):
        raise AssertionError("profile execution must not install the replay hook")

    monkeypatch.setattr(
        v2_runner_module,
        "_use_afd_fullgraph_replay_hook",
        unexpected_replay_hook,
    )
    class_replay = cudagraph_utils.CudaGraphManager.run_fullgraph

    def native_execute(self, *args, **kwargs):
        assert cudagraph_utils.CudaGraphManager.run_fullgraph is class_replay
        native_context = forward_context_module.create_forward_context()
        native_context.additional_kwargs["afd_metadata"].connector.send_attn_output(
            None,
            None,
        )
        return "profile-result"

    monkeypatch.setattr(native_v2.GPUModelRunner, "execute_model", native_execute)

    assert (
        AFDAttentionModelRunnerV2.execute_model(
            runner,
            _scheduler_output(7),
            is_profile=True,
        )
        == "profile-result"
    )

    assert events == ["control_update", "control_send", "data"]
    assert cudagraph_utils.CudaGraphManager.run_fullgraph is class_replay
    assert (
        forward_context_module.create_forward_context is original_create_forward_context
    )


def test_dp1_ordinary_native_path_binds_unpadded_afd_metadata():
    manager = _no_graph_model_manager()
    descriptor, dp_metadata = dp_utils.dispatch_cg_and_sync_dp(
        cudagraph_manager=manager,
        num_reqs=2,
        num_tokens=7,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=False,
    )
    assert dp_metadata is None

    runner = _runner_for_metadata([])
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
        dp_metadata=None,
        ubatch_slices=None,
        batch_descriptor=BatchDescriptor(num_tokens=descriptor.num_tokens),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    runner.install_afd_metadata_on_forward_context(context)
    metadata = context.additional_kwargs["afd_metadata"]
    assert metadata.tokens_lens == [7]
    assert metadata.tokens_unpadded_lens == [7]
    payload = runner.connector.last_payload
    assert payload.dp_metadata_list[0].num_tokens_across_dp_cpu.tolist() == [7]


@pytest.mark.parametrize(
    ("is_profile", "skip_attn", "randomize_inputs"),
    [(False, False, False), (True, True, False), (True, True, True)],
)
def test_dummy_profile_preserves_randomization(
    monkeypatch,
    is_profile,
    skip_attn,
    randomize_inputs,
):  # long-test: native dummy seam
    events: list[str] = []
    runner = _runner_for_metadata(events)
    runner.max_num_reqs = 2
    runner.max_num_tokens = 7
    runner.max_model_len = 7
    runner.speculator = None
    runner.num_speculative_steps = 0
    runner.lora_config = None
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = False

    class KVConnector:
        def set_disabled(self, disabled):
            self.disabled = disabled

    runner.kv_connector = KVConnector()
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
        dp_metadata=None,
        ubatch_slices=None,
        batch_descriptor=BatchDescriptor(num_tokens=7),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )

    def original_create_forward_context():
        return context

    forward_context_module = afd_forward_context.forward_context_module
    monkeypatch.setattr(
        forward_context_module,
        "create_forward_context",
        original_create_forward_context,
    )

    def native_execute(
        self,
        scheduler_output,
        intermediate_tensors=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        is_profile=False,
        context_len=0,
        valid_dummy_state_slots=False,
        randomize_inputs=False,
    ):
        native_context = forward_context_module.create_forward_context()
        native_context.additional_kwargs["afd_metadata"].connector.send_attn_output(
            randomize_inputs,
            None,
        )

    monkeypatch.setattr(native_v2.GPUModelRunner, "execute_model", native_execute)

    assert AFDAttentionModelRunnerV2._dummy_run(
        runner,
        7,
        skip_attn=skip_attn,
        is_profile=is_profile,
        skip_eplb=True,
        randomize_inputs=randomize_inputs,
    ) == (None, None)

    assert runner.connector.last_attn_output is randomize_inputs
    assert events == ["control_update", "control_send", "data"]
    assert runner.kv_connector.disabled is False
    assert (
        forward_context_module.create_forward_context is original_create_forward_context
    )


@pytest.mark.parametrize("raise_in_native", [False, True])
def test_v2_provider_orders_control_before_data_and_always_restores(
    monkeypatch,
    raise_in_native,
):  # long-test: success/failure share one native context and peer message protocol
    events: list[str] = []
    runner = _runner_for_metadata(events)
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
        dp_metadata=None,
        ubatch_slices=None,
        batch_descriptor=BatchDescriptor(num_tokens=7),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )

    def original_create_forward_context():
        return context

    forward_context_module = afd_forward_context.forward_context_module
    monkeypatch.setattr(
        forward_context_module,
        "create_forward_context",
        original_create_forward_context,
    )

    def native_execute(self, *args, **kwargs):
        native_context = forward_context_module.create_forward_context()
        native_context.additional_kwargs["afd_metadata"].connector.send_attn_output(
            None,
            None,
        )
        if raise_in_native:
            raise RuntimeError("native execute failed")
        return "native-result"

    monkeypatch.setattr(native_v2.GPUModelRunner, "execute_model", native_execute)

    if raise_in_native:
        with pytest.raises(RuntimeError, match="native execute failed"):
            AFDAttentionModelRunnerV2.execute_model(runner, _scheduler_output(7))
    else:
        assert (
            AFDAttentionModelRunnerV2.execute_model(
                runner,
                _scheduler_output(7),
            )
            == "native-result"
        )

    assert events == ["control_update", "control_send", "data"]
    assert (
        forward_context_module.create_forward_context is original_create_forward_context
    )
    assert runner.prof.steps == 1


def _active_native_kv_connector(runner, loaded_contexts):
    # Exercise native KV-only context creation with a device-free transport.
    # These are the only compilation fields read by create_forward_context.
    runner.vllm_config.compilation_config.fast_moe_cold_start = False
    runner.vllm_config.compilation_config.static_forward_context = {}
    connector = object.__new__(ActiveKVConnector)
    connector.vllm_config = runner.vllm_config
    connector._disabled = False
    connector._pending_load_kwargs = None
    connector.kv_checksum_worker = None
    connector._kv_checksums = None
    connector._mrope_position_deltas = {}
    connector._polls = False
    connector._poll_error = None
    connector.kv_connector = SimpleNamespace(
        handle_preemptions=lambda _metadata: None,
        bind_connector_metadata=lambda _metadata: None,
        start_load_kv=lambda context, **_kwargs: loaded_contexts.append(context),
        finish_forward=lambda: None,
        wait_for_save=lambda: None,
        get_transfer_results=lambda _finished: SimpleNamespace(
            finished_sending=set(),
            finished_recving={"kv-only"},
            failed_recving=set(),
        ),
        get_block_ids_with_load_errors=set,
        get_kv_connector_stats=lambda: None,
        get_kv_connector_kv_cache_events=lambda: None,
        build_connector_worker_meta=lambda: None,
        clear_connector_metadata=lambda: None,
    )
    return connector


@pytest.mark.parametrize("has_sync_kv_loads", [False, True])
def test_v2_idle_native_kv_helper_context_does_not_publish_afd_control(
    has_sync_kv_loads,
):
    events: list[str] = []
    runner = _runner_for_metadata(events)
    loaded_contexts: list[ForwardContext] = []
    connector = _active_native_kv_connector(runner, loaded_contexts)
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=0,
        kv_connector_metadata=object(),
        has_sync_kv_loads=has_sync_kv_loads,
        has_pending_kv_transfers=True,
        finished_req_ids=set(),
    )

    with (
        afd_forward_context.use_afd_metadata_provider(
            runner.install_afd_metadata_on_forward_context
        ),
        override_forward_context(None),
    ):
        output = connector.no_forward(scheduler_output)

    assert output.kv_connector_output.finished_recving == {"kv-only"}
    assert len(loaded_contexts) == 1
    context = loaded_contexts[0]
    assert context.attn_metadata is None
    assert context.batch_descriptor is None
    assert context.ubatch_slices is None
    assert "afd_metadata" not in context.additional_kwargs
    assert events == []


def test_v2_eager_native_kv_helper_context_preserves_pending_afd_transaction():
    events: list[str] = []
    runner = _runner_for_metadata(events)
    model_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
        dp_metadata=None,
        ubatch_slices=None,
        batch_descriptor=BatchDescriptor(num_tokens=7),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    runner.install_afd_metadata_on_forward_context(model_context)
    loaded_contexts: list[ForwardContext] = []
    connector = _active_native_kv_connector(runner, loaded_contexts)
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=7,
        kv_connector_metadata=object(),
        has_sync_kv_loads=False,
        has_pending_kv_transfers=True,
        finished_req_ids=set(),
    )

    with afd_forward_context.use_afd_metadata_provider(
        runner.install_afd_metadata_on_forward_context
    ):
        with override_forward_context(model_context):
            connector.pre_forward(scheduler_output)
            connector.finish_forward()
        # Native eager execution starts asynchronous KV loading after leaving
        # the model context, while the AFD execute_model provider is still live.
        with override_forward_context(None):
            output = connector.post_forward(scheduler_output.finished_req_ids)

    assert output.finished_recving == {"kv-only"}
    assert len(loaded_contexts) == 1
    context = loaded_contexts[0]
    assert context.attn_metadata is None
    assert context.batch_descriptor is None
    assert "afd_metadata" not in context.additional_kwargs
    assert events == ["control_update", "control_send"]


def test_v2_repeated_execute_reinstalls_provider_and_advances_transactions(
    monkeypatch,
):  # long-test: consecutive public execute calls require distinct wire transactions
    events: list[str] = []
    runner = _runner_for_metadata(events)
    contexts: list[ForwardContext] = []
    transaction_ids: list[str] = []

    def original_create_forward_context():
        context = ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
            additional_kwargs={},
            dp_metadata=None,
            ubatch_slices=None,
            batch_descriptor=BatchDescriptor(num_tokens=7),
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        )
        contexts.append(context)
        return context

    forward_context_module = afd_forward_context.forward_context_module
    monkeypatch.setattr(
        forward_context_module,
        "create_forward_context",
        original_create_forward_context,
    )

    def native_execute(self, *args, **kwargs):
        context = forward_context_module.create_forward_context()
        metadata = context.additional_kwargs["afd_metadata"]
        transaction_ids.append(metadata.transaction_id)
        metadata.connector.send_attn_output(None, None)
        return "native-result"

    monkeypatch.setattr(native_v2.GPUModelRunner, "execute_model", native_execute)

    for _ in range(2):
        assert (
            AFDAttentionModelRunnerV2.execute_model(
                runner,
                _scheduler_output(7),
            )
            == "native-result"
        )
        assert (
            forward_context_module.create_forward_context
            is original_create_forward_context
        )

    assert len(contexts) == 2
    assert transaction_ids == ["afd-0", "afd-1"]
    assert events == [
        "control_update",
        "control_send",
        "data",
        "control_update",
        "control_send",
        "data",
    ]
    assert runner.prof.steps == 2


@pytest.mark.parametrize("failure", ["profiler", "native", "connector"])
def test_v2_shutdown_runs_all_cleanup_layers_when_each_layer_fails(
    monkeypatch,
    failure,
):
    events: list[str] = []
    runner = object.__new__(AFDAttentionModelRunnerV2)
    runner.prof = _StepProfiler()
    runner._afd_pending_metadata = object()
    runner.connector = _RecordingConnector(events)

    def stop_profiler(profiler):
        events.append("profiler")
        if failure == "profiler":
            raise RuntimeError("profiler failed")

    def native_shutdown(self):
        events.append("native")
        if failure == "native":
            raise RuntimeError("native failed")

    def close_connector():
        events.append("connector")
        if failure == "connector":
            raise RuntimeError("connector failed")

    monkeypatch.setattr(runner.connector, "close", close_connector)
    monkeypatch.setattr(
        "afd_plugin.v1.worker.attention_model_runner_v2.stop_afd_gpu_profiler",
        stop_profiler,
    )
    monkeypatch.setattr(native_v2.GPUModelRunner, "shutdown", native_shutdown)

    with pytest.raises(RuntimeError, match=failure):
        AFDAttentionModelRunnerV2.shutdown(runner)

    assert events == ["profiler", "native", "connector"]


def _patch_v2_constructor_dependencies(monkeypatch, connector):
    config = _v2_config()

    monkeypatch.setattr(
        "afd_plugin.v1.worker.attention_model_runner_v2._resolve_world_ranks",
        lambda: (0, 0),
    )
    monkeypatch.setattr(
        (
            "afd_plugin.v1.worker.attention_model_runner_v2."
            "AFDConnectorFactory.create_connector"
        ),
        lambda *args, **kwargs: connector,
    )
    return config


@pytest.mark.parametrize("inject_model", [False, True])
def test_v2_load_model_preserves_native_model_and_connects_after_load(
    monkeypatch, inject_model
):
    events: list[str] = []
    native_model = torch.nn.Identity()
    injected_model = torch.nn.Identity() if inject_model else None

    class Connector:
        is_initialized = False

        def init_afd_connector(self):
            events.append("connector_init")
            self.is_initialized = True

    def native_load(self, load_dummy_weights=False, *args, model=None, **kwargs):
        events.append(f"native_load:{load_dummy_weights}")
        self.model = native_model if model is None else model

    runner = object.__new__(AFDAttentionModelRunnerV2)
    runner.connector = Connector()
    runner.speculative_config = None
    monkeypatch.setattr(native_v2.GPUModelRunner, "load_model", native_load)

    runner.load_model(load_dummy_weights=True, model=injected_model)

    assert runner.model is (injected_model if inject_model else native_model)
    assert events == ["native_load:True", "connector_init"]
    assert runner.connector.is_initialized


@pytest.mark.parametrize(
    ("speculative", "scoped"),
    [
        ({"revision": "refs/pr/1", "target_revision": "refs/pr/1"}, True),
        ({"model": "another-org/DeepSeek-V4.1-Flash"}, False),
    ],
    ids=["same-pinned-revision", "other-checkpoint"],
)
def test_v2_load_model_loads_only_a_v41_dspark_drafter_in_its_scope(
    monkeypatch, speculative, scoped
):
    """Why: on Attention, the target checkpoint's own DSpark drafter must load
    with all its experts on the rank (the scope binds that load), and no other
    speculator or checkpoint's drafter may. The startup check's tests cover
    which drafters count as the target's own."""
    gpu_dspark = pytest.importorskip(
        "afd_plugin.compat.patches.gpu_deepseek_v41_dspark"
    )
    events: list[str] = []
    speculator = object()

    @contextmanager
    def drafter_scope(bound_speculator):
        assert bound_speculator is speculator
        events.append("scope_enter")
        yield
        events.append("scope_exit")

    class Connector:
        is_initialized = False

        def init_afd_connector(self):
            events.append("connector_init")
            self.is_initialized = True

    def native_load(self, load_dummy_weights=False, *args, model=None, **kwargs):
        events.append("native_load")

    runner = object.__new__(AFDAttentionModelRunnerV2)
    runner.connector = Connector()
    runner.speculator = speculator
    runner.speculative_config = v41_speculative_config(**speculative)
    monkeypatch.setattr(native_v2.GPUModelRunner, "load_model", native_load)
    monkeypatch.setattr(gpu_dspark, "use_v41_dspark_drafter", drafter_scope)

    runner.load_model()

    loads = ["scope_enter", "native_load", "scope_exit"] if scoped else ["native_load"]
    assert events == [*loads, "connector_init"]


def test_v2_load_model_builds_the_gemma4_assistant_without_expert_parallelism(
    monkeypatch,
):
    """Why: vLLM builds the MTP assistant's config inside native loading as a
    copy of Attention's, and rejects expert parallelism for a model without
    experts. The rest of Attention's config still applies to the assistant."""

    def config(model: str, expert_parallel: bool) -> SimpleNamespace:
        return SimpleNamespace(
            model_config=model,
            parallel_config=SimpleNamespace(
                enable_expert_parallel=expert_parallel, data_parallel_index=1
            ),
            attention_config=SimpleNamespace(backend="TRITON_ATTN"),
        )

    class Speculator:
        vllm_config = config("target", True)
        speculative_config = SimpleNamespace(
            draft_model_config="assistant",
            apply_draft_eplb_overrides=lambda target: target,
        )

        def _create_draft_vllm_config(self):
            return "native"

    def native_load(self, load_dummy_weights=False, *args, model=None, **kwargs):
        built.append(self.speculator._create_draft_vllm_config())

    built: list[SimpleNamespace] = []
    runner = object.__new__(AFDAttentionModelRunnerV2)
    runner.connector = SimpleNamespace(is_initialized=True)
    runner.speculator = Speculator()
    runner.speculative_config = SimpleNamespace(
        use_dspark=lambda: False,
        speculator_config=Gemma4MTPSpeculatorConfig(None),
    )
    monkeypatch.setattr(native_v2.GPUModelRunner, "load_model", native_load)
    monkeypatch.setattr(
        gpu_gemma4_mtp,
        "replace",
        lambda config, **changes: SimpleNamespace(**{**vars(config), **changes}),
    )

    runner.load_model()

    assert built == [config("assistant", False)]
    assert runner.speculator.vllm_config == config("target", True)
    assert runner.speculator._create_draft_vllm_config() == "native"


def test_v2_constructor_rejects_missing_control_plane_and_cleans_native(
    monkeypatch,
):
    events: list[str] = []

    class Connector:
        control_plane = None

        def close(self):
            events.append("connector")

    def native_init(self, vllm_config, device):
        events.append("native_init")
        self.vllm_config = vllm_config

    def native_shutdown(self):
        events.append("native_shutdown")

    monkeypatch.setattr(native_v2.GPUModelRunner, "__init__", native_init)
    monkeypatch.setattr(native_v2.GPUModelRunner, "shutdown", native_shutdown)
    config = _patch_v2_constructor_dependencies(monkeypatch, Connector())

    with pytest.raises(RuntimeError, match="control-plane"):
        AFDAttentionModelRunnerV2(config, torch.device("cpu"))

    assert events == ["native_init", "connector", "native_shutdown"]


@pytest.fixture(
    params=[
        pytest.param(
            (
                attention_worker,
                attention_worker.AFDAttentionWorker,
                "AFDAttentionModelRunnerV2",
                "attention",
            ),
            id="attention",
        ),
        pytest.param(
            (ffn_worker, AFDFFNWorker, "GPUFFNRoutedExpertsModelRunner", "ffn"),
            id="ffn",
        ),
    ]
)
def gpu_worker_case(request):
    return request.param


def _prepare_gpu_worker_runtime(monkeypatch, worker_case, runner_cls):
    worker_module, worker_cls, runner_name, role = worker_case
    worker = _prepare_worker(worker_cls, _v2_config(role=role))
    monkeypatch.setattr(worker_module, runner_name, runner_cls)
    monkeypatch.setattr(native_v2, "GPUModelRunner", _NativeRunnerSentinel)
    monkeypatch.setattr(worker_module.Worker, "init_device", _fake_worker_init)
    monkeypatch.setattr(
        worker_module,
        "assert_compatible_afd_stack",
        lambda *args, **kwargs: AFDConfig(role=role),
    )
    monkeypatch.setattr(worker_module.torch.accelerator, "empty_cache", lambda: None)
    return worker


def test_v2_worker_factory_selects_plugin_runner_and_preserves_native_consumer(
    monkeypatch, gpu_worker_case
):
    worker = _prepare_gpu_worker_runtime(monkeypatch, gpu_worker_case, _RunnerRecorder)
    expected = {
        "attention": "AFDDeepseekV2ForCausalLM",
        "ffn": "AFDDeepseekV2RoutedExperts",
    }

    worker.init_device()

    assert type(worker.model_runner) is _RunnerRecorder
    assert worker.model_config is worker.vllm_config.model_config
    role = gpu_worker_case[-1]
    assert worker.model_config.hf_config.architectures == [expected[role]]
    assert type(_construct_like_native_worker(worker)) is _NativeRunnerSentinel


def test_worker_factory_failure_preserves_native_construction(
    monkeypatch, gpu_worker_case
):
    class RaisingRunner:
        def __init__(self, vllm_config, device, *, afd_cudagraph_policy=None):
            raise RuntimeError("runner construction failed")

    worker = _prepare_gpu_worker_runtime(monkeypatch, gpu_worker_case, RaisingRunner)

    with pytest.raises(RuntimeError, match="runner construction failed"):
        worker.init_device()

    assert type(_construct_like_native_worker(worker)) is _NativeRunnerSentinel


@pytest.mark.parametrize(
    ("afd", "message"),
    [
        ({"connector": "P2pNcclAFDConnector"}, "AFD connector must be one of"),
        ({"afd_connector": "P2pNcclAFDConnector"}, "AFD connector must be one of"),
        ({}, "requires compute_gate_on_attention=true"),
    ],
    ids=["p2p", "p2p-alias", "no-connector"],
)
def test_worker_rejects_config_before_native_init(
    monkeypatch, gpu_worker_case, afd, message
):
    """Why: vLLM's ``Worker.init_device`` starts distributed communication, so
    the preflight of both roles must reject a wrong config first, such as one
    written for the removed GPU P2P connector."""
    worker_module, _, _, role = gpu_worker_case
    worker = _prepare_gpu_worker_runtime(monkeypatch, gpu_worker_case, _RunnerRecorder)
    worker.vllm_config.additional_config["afd"] = {"role": role, **afd}
    native_inits: list[object] = []
    monkeypatch.setattr(
        worker_module.Worker, "init_device", lambda self: native_inits.append(self)
    )

    with pytest.raises((RuntimeError, ValueError), match=message):
        worker.init_device()

    assert not native_inits


def _glm_ffn_config():
    config = _v2_config(role="ffn", architecture="GlmMoeDsaForCausalLM")
    # torchrun: the executor both FFN hosts share.
    config.parallel_config.distributed_executor_backend = "external_launcher"
    return config


class _ReachedNativeInitError(Exception):
    pass


def _reached_native_init(*args, **kwargs):
    raise _ReachedNativeInitError


def test_glm_ffn_worker_is_rejected_where_the_ffn_service_is_admitted(monkeypatch):
    """With the same executor, AFDFFNWorker rejects GLM-5.x before native
    initialization, and the standalone FFN service admits it.

    Why: a torchrun ``vllm serve`` FFN Worker also runs under
    ``external_launcher``, so only the caller can tell the hosts apart.
    """
    from afd_plugin.ffn_faas.platforms.gpu.backend import DeepEPM2NFFNBackend

    worker = _prepare_worker(AFDFFNWorker, _glm_ffn_config())
    monkeypatch.setattr(ffn_worker.Worker, "init_device", _reached_native_init)
    monkeypatch.setattr(
        ffn_worker,
        "assert_compatible_afd_stack",
        lambda config, **kwargs: parse_afd_config(config, expected_role="ffn"),
    )
    with pytest.raises(RuntimeError, match="standalone FFN service"):
        worker.init_device()

    backend = object.__new__(DeepEPM2NFFNBackend)
    backend.args = None
    backend.environment = SimpleNamespace(
        build_config=lambda args: _glm_ffn_config(),
        # Admitted: the service goes on to select its GPU.
        initialize_device=_reached_native_init,
    )
    with pytest.raises(_ReachedNativeInitError):
        backend.prepare(service=None)


@pytest.fixture
def stage_input_runner(monkeypatch):
    from afd_plugin.compat.patches import gpu_deepseek_v4_dbo as patches

    def build(capacity=35, groups=2, device="cuda"):
        runner = _runner_for_metadata([])
        runner.vllm_config.model_config.hf_config.model_type = "deepseek_v4"
        runner.device = SimpleNamespace(type=device)
        if device == "cuda":
            runner._afd_v4_ubatch_inputs = None
        runner.input_buffers = InputBuffers(8, capacity, torch.device("cpu"))
        runner.block_tables = SimpleNamespace(
            slot_mappings=torch.empty((groups, capacity), dtype=torch.int64)
        )
        runner.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[f"kv{i}"]) for i in range(groups)
            ]
        )
        if device == "npu":
            runner.model_state = NPUAttentionMetadataState()
            runner.ubatch_runner = PreparedNPUUBatchRunner(
                runner.model_state, runner.kv_cache_config
            )
        else:
            runner.model_state = AttentionMetadataState()
            runner.ubatch_runner = PreparedUBatchRunner(
                runner.model_state, runner.kv_cache_config
            )
            monkeypatch.setattr(
                patches, "dbo_current_ubatch_id", lambda: runner.ubatch_runner.stage
            )
        return runner

    return build


def _stage_test_inputs(runner, offset):
    batch = InputBatch.make_dummy(2, 28, runner.input_buffers)
    batch.positions.copy_(torch.arange(28) + offset)
    slots = runner.block_tables.slot_mappings[:, :28]
    slots.copy_(torch.arange(slots.numel()).reshape(slots.shape) + offset)
    return batch, slots


@pytest.mark.parametrize(
    "mode,capacity,groups",
    [
        (CUDAGraphMode.NONE, 35, 2),
        (CUDAGraphMode.FULL, 35, 2),
        (CUDAGraphMode.FULL, 40, 2),
        (CUDAGraphMode.FULL, 35, 1),
    ],
)
def test_v4_stage_inputs_stay_aligned_and_refresh_for_eager_or_replay(
    stage_input_runner, mode, capacity, groups
):  # long-test: observe two requests through metadata and model-input boundaries.
    runner = stage_input_runner(capacity, groups)
    saved = []
    for offset in (0, 100):
        batch, slots = _stage_test_inputs(runner, offset)
        with v2_runner_module._use_afd_ubatch_preparation(runner):
            prepared = runner.ubatch_runner.prepare(
                batch,
                (),
                slots,
                _batch_desc(mode),
                for_capture=offset == 0 and mode == CUDAGraphMode.FULL,
            )
            for stage, context in enumerate(prepared.forward_contexts):
                runner.ubatch_runner.stage = stage
                positions = runner.ubatch_runner.begin_capturable_run(
                    lambda **kwargs: kwargs["positions"],
                    {"positions": batch.positions},
                    prepared,
                )()
                token_slice = prepared.slices[stage].token_slice
                assert torch.equal(positions, batch.positions[token_slice])
                assert positions.data_ptr() % 64 == 0
                tensors = [positions]
                for group in range(groups):
                    metadata = context.attn_metadata[f"kv{group}"]
                    assert metadata.positions.data_ptr() == positions.data_ptr()
                    assert torch.equal(metadata.slot_mapping, slots[group, token_slice])
                    assert metadata.slot_mapping.data_ptr() % 64 == 0
                    if mode == CUDAGraphMode.NONE or offset == 0:
                        assert (
                            context.slot_mapping[f"kv{group}"].data_ptr()
                            == metadata.slot_mapping.data_ptr()
                        )
                    tensors.append(metadata.slot_mapping)
                if offset == 0:
                    saved.append(tensors)
                else:
                    for before, after in zip(saved[stage], tensors, strict=True):
                        assert before.data_ptr() == after.data_ptr()
                        assert torch.equal(before, after)


@pytest.mark.parametrize("failure", ["prepare", "model"])
def test_v4_ubatch_failure_restores_native_inputs(stage_input_runner, failure):
    runner = stage_input_runner()
    batch, slots = _stage_test_inputs(runner, 0)
    if failure == "prepare":
        runner.model_state.prepare_error = ValueError("step failed")

    def fail(**kwargs):
        raise ValueError("step failed")

    with (
        pytest.raises(ValueError, match="step failed"),
        v2_runner_module._use_afd_ubatch_preparation(runner),
    ):
        prepared = runner.ubatch_runner.prepare(
            batch, (), slots, _batch_desc(CUDAGraphMode.NONE)
        )
        runner.ubatch_runner.begin_capturable_run(
            fail, {"positions": batch.positions}, prepared
        )()
    runner.model_state.prepare_error = None
    prepared = runner.ubatch_runner.prepare(
        batch, (), slots, _batch_desc(CUDAGraphMode.NONE)
    )
    for stage, context in enumerate(prepared.forward_contexts):
        metadata = context.attn_metadata["kv0"]
        assert (
            metadata.positions.data_ptr()
            == batch.positions[prepared.slices[stage].token_slice].data_ptr()
        )
        assert "afd_metadata" not in context.additional_kwargs
    positions = runner.ubatch_runner.begin_capturable_run(
        lambda **kwargs: kwargs["positions"], {"positions": batch.positions}, prepared
    )()
    assert (
        positions.data_ptr()
        == batch.positions[
            prepared.slices[runner.ubatch_runner.stage].token_slice
        ].data_ptr()
    )


def test_npu_v4_keeps_native_preparation_and_stage_inputs(stage_input_runner):
    runner = stage_input_runner(device="npu")
    batch, slots = _stage_test_inputs(runner, 0)
    with v2_runner_module._use_afd_ubatch_preparation(runner):
        prepared = runner.ubatch_runner.prepare(
            batch, (), slots, _batch_desc(CUDAGraphMode.NONE)
        )
    for stage, context in enumerate(prepared.forward_contexts):
        assert context.additional_kwargs["platform_stage"] == stage
        assert context.additional_kwargs["afd_metadata"].tokens_lens == [14]
        assert (
            context.attn_metadata["kv0"].positions.data_ptr()
            == batch.positions[prepared.slices[stage].token_slice].data_ptr()
        )
    native = runner.ubatch_runner.prepare(
        batch, (), slots, _batch_desc(CUDAGraphMode.NONE)
    )
    assert [context.additional_kwargs for context in native.forward_contexts] == [
        {"platform_stage": 0},
        {"platform_stage": 1},
    ]


@pytest.mark.parametrize(
    "device,model_type,use_ubatching",
    [
        ("cuda", "deepseek_v4", True),
        ("cpu", "deepseek_v4", True),
        ("cuda", "deepseek_v2", True),
        ("cuda", "deepseek_v4", False),
    ],
)
def test_profile_reserves_workspace_only_for_cuda_v4_ubatching(
    monkeypatch, device, model_type, use_ubatching
):
    case = WorkspaceCase(monkeypatch)
    case.config.model_config.hf_config.model_type = model_type
    case.config.parallel_config.use_ubatching = use_ubatching
    runner = object.__new__(AFDAttentionModelRunnerV2)
    runner.vllm_config = case.config
    runner.parallel_config = case.config.parallel_config
    runner.device = torch.device(device)
    runner.model = case.model
    # The native profile locks capacity. Later owners must already be reserved.
    monkeypatch.setattr(
        native_v2.GPUModelRunner,
        "profile_run",
        lambda *args, **kwargs: case.manager.lock(),
    )
    runner.profile_run()
    if device == "cuda" and model_type == "deepseek_v4" and use_ubatching:
        views = [case.request(ubatch, lane) for ubatch in range(2) for lane in range(2)]
        assert len({view.data_ptr() for view in views}) == 4
    else:
        with pytest.raises(AssertionError, match="Workspace growth is not allowed"):
            case.request(1, 1)


@pytest.fixture
def npu_v4_ubatch_case():
    events: list[str] = []
    runner = _runner_for_metadata(events, data_parallel_size=2)
    runner.device = SimpleNamespace(type="npu")
    runner.vllm_config.model_config.hf_config.model_type = "deepseek_v4"
    runner.model_state = NPUAttentionMetadataState()
    runner.kv_cache_config = SimpleNamespace()
    runner.ubatch_runner = PreparedNPUUBatchRunner(
        runner.model_state, runner.kv_cache_config
    )
    input_buffers = InputBuffers(4, 8, torch.device("cpu"))
    batch = InputBatch.make_dummy(2, 8, input_buffers)
    batch.positions.copy_(torch.arange(8))
    return runner, batch, torch.arange(8).reshape(1, 8), events


@pytest.mark.parametrize(
    "has_control_plane", [False, True], ids=["async", "control-plane"]
)
def test_npu_v4_ubatch_preparation_preserves_native_context_and_control(
    npu_v4_ubatch_case, has_control_plane
):
    runner, batch, slots, events = npu_v4_ubatch_case
    if not has_control_plane:
        runner.connector.control_plane = None

    with v2_runner_module._use_afd_ubatch_preparation(runner):
        prepared = runner.ubatch_runner.prepare(
            batch, (), slots, _batch_desc(CUDAGraphMode.NONE)
        )

    for stage, context in enumerate(prepared.forward_contexts):
        metadata = context.additional_kwargs["afd_metadata"]
        assert context.additional_kwargs["platform_stage"] == stage
        assert metadata.stage_idx == stage
        assert metadata.tokens_lens == [4]
        assert metadata.tokens_unpadded_lens == [4]
        assert context.attn_metadata["kv0"].stage == stage
        assert torch.equal(
            context.attn_metadata["kv0"].positions,
            batch.positions[stage * 4 : (stage + 1) * 4],
        )
        assert torch.equal(
            context.slot_mapping["kv0"], slots[0, stage * 4 : (stage + 1) * 4]
        )
    expected_events = ["control_update", "control_send"] if has_control_plane else []
    assert events == expected_events
    if has_control_plane:
        payload = runner.connector.last_payload
        assert list(payload.dp_metadata_list) == [0, 1]
        assert [
            m.num_tokens_across_dp_cpu.tolist()
            for m in payload.dp_metadata_list.values()
        ] == [[4, 4], [4, 4]]

    native = runner.ubatch_runner.prepare(
        batch, (), slots, _batch_desc(CUDAGraphMode.NONE)
    )
    assert [context.additional_kwargs for context in native.forward_contexts] == [
        {"platform_stage": 0},
        {"platform_stage": 1},
    ]
    assert events == expected_events


def test_npu_v4_ubatch_prepare_error_restores_native_preparation(npu_v4_ubatch_case):
    runner, batch, slots, events = npu_v4_ubatch_case
    runner.model_state.prepare_error = ValueError("native preparation failed")
    with (
        pytest.raises(ValueError, match="native preparation failed"),
        v2_runner_module._use_afd_ubatch_preparation(runner),
    ):
        runner.ubatch_runner.prepare(batch, (), slots, _batch_desc(CUDAGraphMode.NONE))
    runner.model_state.prepare_error = None

    native = runner.ubatch_runner.prepare(
        batch, (), slots, _batch_desc(CUDAGraphMode.NONE)
    )
    assert [context.additional_kwargs for context in native.forward_contexts] == [
        {"platform_stage": 0},
        {"platform_stage": 1},
    ]
    assert events == []
