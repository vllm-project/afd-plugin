# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""CPU-only contracts for the native Ascend ModelRunner V2 wrapper."""

from __future__ import annotations

import inspect
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_ascend")

from vllm.config import CUDAGraphMode  # noqa: E402
from vllm.v1.worker.dp_utils import should_skip_dp_coordination  # noqa: E402
from vllm.v1.worker.gpu import cudagraph_utils, dp_utils, ubatch_utils  # noqa: E402
from vllm.v1.worker.gpu import model_runner as native_v2  # noqa: E402
from vllm_ascend.worker.v2.input_batch import (  # noqa: E402
    AscendInputBatch,
    AscendInputBuffers,
)
from vllm_ascend.worker.v2.model_runner import NPUModelRunner  # noqa: E402

from afd_plugin.compat.patches.npu import mrv2_ubatching as patches  # noqa: E402
from afd_plugin.v1.worker.npu import attention_model_runner_v2 as npu_v2  # noqa: E402
from afd_plugin.v1.worker.npu import ubatch_runner as npu_ubatch  # noqa: E402
from afd_plugin.v1.worker.npu.ubatch_runner import (  # noqa: E402
    _parent_rows_from_slices,
)
from tests.unit.fakes.vllm_config import npu_v41_dbo_config  # noqa: E402

Runner = npu_v2.AFDNPUAttentionModelRunnerV2


def _runner(*, async_dp=False, pd_role=None):
    runner = object.__new__(Runner)
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        additional_config={
            "afd": {
                "role": "attention",
                "async": async_dp,
                "connector": "CAMAsyncAFDConnector"
                if async_dp
                else "CAMP2pAFDConnector",
            }
        },
        parallel_config=SimpleNamespace(enable_dbo=False, use_ubatching=False),
    )
    runner.compilation_config = runner.vllm_config.compilation_config
    runner.input_buffers = SimpleNamespace(dummy_num_tokens=None)
    runner.speculator = None
    runner.kv_connector = native_v2.NO_OP_KV_CONNECTOR
    runner.max_num_tokens = 7
    runner.debugger = None
    runner.afd_config = SimpleNamespace(
        async_dp=async_dp, num_attention_ranks=2, num_ffn_ranks=2
    )
    runner.connector = SimpleNamespace(
        extra_info=SimpleNamespace(),
        control_plane=None if async_dp else object(),
        attention_step=nullcontext,
    )
    runner.cudagraph_manager = None
    runner.ubatch_runner = None
    runner.prof = object()
    runner._afd_pending_metadata = object()
    runner._afd_suppress_metadata_send = True
    runner._is_warmup = True
    runner._afd_is_graph_capturing = True
    runner._afd_is_graph_replaying = True
    runner._afd_is_profile = False
    if pd_role:
        runner.vllm_config = npu_v41_dbo_config(attention=4, ffn=4)
        runner.vllm_config.engram_config.dp_shared_memory = True
        runner.vllm_config.parallel_config.enable_dbo = pd_role == "pa"
        runner.vllm_config.parallel_config.data_parallel_size = 2
        afd = runner.vllm_config.additional_config["afd"]
        afd["ffn_compute_backend"] = "mega_ffn"
        afd["mega_ffn_execution_mode"] = "persistent"
        afd["connector_extra_config"].update(
            cam_version="v2",
            attention_topology="mixed",
            cam_v2_pd_role=pd_role,
            num_pa_dps=2,
        )
    return runner


def test_kv_control_context_does_not_publish_afd_metadata():
    runner = _runner()
    runner.vllm_config.kv_transfer_config, runner._afd_pending_metadata = object(), None
    context = SimpleNamespace(attn_metadata=None, batch_descriptor=None)
    context.additional_kwargs, context.ubatch_slices = {}, None
    runner.install_afd_metadata_on_forward_context(context)
    assert context.additional_kwargs == {}


@pytest.mark.parametrize(
    "role,kv_name",
    [
        (None, None),
        ("pa", None),
        ("da", "MooncakeConnectorV2"),
        ("pa", "MooncakeHybridConnector"),
        ("da", "MooncakeHybridConnector"),
    ],
)
@pytest.mark.parametrize(
    "failure", [None, "profiler", "abort", "native", "connector", "kv"]
)
def test_shutdown_joins_native_children_and_releases_owned_stage_state(
    monkeypatch, failure, role, kv_name
):
    runner = _runner(async_dp=role is not None, pd_role=role)
    if kv_name:
        runner.vllm_config.kv_transfer_config = SimpleNamespace(kv_connector=kv_name)
    hybrid = kv_name == "MooncakeHybridConnector"
    calls = []

    def call(name):
        calls.append(name)
        if failure == name:
            raise RuntimeError(name)

    runner.ubatch_runner = SimpleNamespace(abort_pending_run=lambda: call("abort"))
    runner.connector.close = lambda: call("connector")
    monkeypatch.setattr(npu_v2, "stop_afd_npu_profiler", lambda _: call("profiler"))
    monkeypatch.setattr(NPUModelRunner, "shutdown", lambda _: call("native"))
    monkeypatch.setattr(npu_v2.global_te, "unregister_buffer", lambda: call("kv"))
    if failure and (failure != "kv" or hybrid):
        with pytest.raises(RuntimeError, match=failure):
            runner.shutdown()
    else:
        runner.shutdown()
    # No active stage may publish after CAM closes. Eager V4.1 peers
    # finish the transport handshake before freeing the Engram tables.
    teardown = ["connector", "native"] if role else ["native", "connector"]
    if hybrid:
        teardown.insert(1, "kv")
    if failure == "abort":
        teardown = []
    elif role and failure in teardown:
        teardown = teardown[: teardown.index(failure) + 1]
    assert calls == ["profiler", "abort", *teardown]
    released = "native" in teardown and failure != "native"
    assert (runner.ubatch_runner is None) is released


@pytest.mark.parametrize("fail_update", [False, True])
def test_ubatch_replay_supplies_fresh_stages_and_keeps_native_cleanup(
    monkeypatch, fail_update
):
    from vllm_ascend.attention import mla_v1
    from vllm_ascend.worker.v2 import aclgraph_utils

    runner = object.__new__(npu_ubatch.NPUUBatchRunner)
    runner._prepared_state = SimpleNamespace(
        slices=[SimpleNamespace(num_tokens=4), SimpleNamespace(num_tokens=4)],
        forward_contexts=[
            SimpleNamespace(attn_metadata={"layer": 17}),
            SimpleNamespace(attn_metadata={"layer": 41}),
        ],
    )
    calls = []
    manager = object.__new__(npu_ubatch.ModelAclGraphManager)
    manager.vllm_config = object()
    manager.update_stream = object()
    manager.model_runner = SimpleNamespace(
        attn_groups=[[SimpleNamespace(backend=mla_v1.AscendMLABackend)]],
        model_state=SimpleNamespace(
            attn_metadata={"layer": "parent"},
            device_metadata=SimpleNamespace(
                finish_replay=lambda: calls.append("cleanup"),
            ),
        ),
    )
    desc = cudagraph_utils.BatchExecutionDescriptor(
        CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, num_ubatches=2
    )
    monkeypatch.setattr(aclgraph_utils, "set_current_vllm_config", nullcontext)
    # This fixture supplies the ordinary MLA backend without a live vLLM config.
    monkeypatch.setattr(mla_v1, "is_dcp_enabled", lambda: False, raising=False)

    def replay(descriptor, metadata):
        assert descriptor is desc
        calls.append("update")
        if fail_update:
            raise RuntimeError("update failed")
        return [stage["layer"] for stage in metadata]

    manager._updatable_graph_replay = replay
    if fail_update:
        with pytest.raises(RuntimeError, match="update failed"):
            runner.run_fullgraph(manager, desc)
    else:
        assert runner.run_fullgraph(manager, desc) == [17, 41]
    assert calls == ["update", "cleanup"]
    assert manager._updatable_graph_replay is replay


@pytest.mark.parametrize(("use_pcp", "max_metadata_reqs"), [(False, 5), (True, 9)])
def test_kv_initialization_sizes_each_stage_from_the_native_manager_table(
    monkeypatch, use_pcp, max_metadata_reqs
):
    runner = _runner()
    stages = [
        SimpleNamespace(
            kernel_block_table=torch.full((1, 4, 2), value),
            kernel_block_size=4,
            kv_cache_spec=SimpleNamespace(block_size=8),
            kv_cache_group_id=0,
        )
        for value in (1, 2)
    ]

    def init_native(self, *_args):
        self.max_num_reqs = 4
        self.pcp_manager = SimpleNamespace(max_num_local_reqs=8) if use_pcp else None
        self.block_tables = SimpleNamespace(
            block_tables=[SimpleNamespace(gpu=torch.empty(4, 6))],
        )
        self.ubatch_runner = SimpleNamespace(
            stage_attn_groups=[[[stage]] for stage in stages],
        )

    monkeypatch.setattr(NPUModelRunner, "initialize_kv_cache", init_native)
    runner.initialize_kv_cache(object())
    for value, stage in enumerate(stages, start=1):
        table = stage.kernel_block_table
        assert table.shape == (1, max_metadata_reqs, 12)
        assert table[0, :4, :2].tolist() == [[value, value]] * 4
    assert stages[0].kernel_block_table.data_ptr() != (
        stages[1].kernel_block_table.data_ptr()
    )


@pytest.mark.parametrize("profile_only", [False, True])
@pytest.mark.parametrize("raise_in_native", [False, True])
@pytest.mark.parametrize("async_dp", [False, True])
def test_capture_forwards_new_inputs_and_restores(  # long-test: capture lifecycle
    monkeypatch, profile_only, raise_in_native, async_dp
):
    runner = _runner(async_dp=async_dp)
    descs = [
        cudagraph_utils.BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_reqs=1, num_tokens=8
        ),
        cudagraph_utils.BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_reqs=2, num_tokens=16
        ),
        cudagraph_utils.BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL, num_reqs=3, num_tokens=32
        ),
    ]
    runner.cudagraph_manager = SimpleNamespace(
        _capture_descs={CUDAGraphMode.FULL: descs},
        _max_full_descs_to_capture=2 if profile_only else None,
    )
    events = []
    runner.build_afd_metadata = lambda _slices, tokens: SimpleNamespace(tokens=tokens)
    runner.build_capture_dp_metadata = lambda tokens: tokens
    runner.send_dp_metadata = lambda tokens, _slices: events.append(
        (tokens, runner._is_warmup, runner._afd_is_graph_capturing)
    )
    runner.install_afd_metadata_on_forward_context = lambda _ctx: None
    original_prepare = cudagraph_utils.prepare_inputs_to_capture
    sentinels = [object() for _ in range(6)]
    prepare_calls = []

    def native_prepare(*args, **kwargs):
        bound = inspect.signature(original_prepare).bind(*args, **kwargs).arguments
        prepare_calls.append(
            (
                tuple(
                    bound[key]
                    for key in (
                        "num_reqs",
                        "num_tokens",
                        "model_state",
                        "input_buffers",
                        "block_tables",
                        "attn_groups",
                        "kv_cache_config",
                    )
                ),
                {
                    key: bound[key]
                    for key in (
                        "full_cudagraph",
                        "max_query_len",
                        "pcp_manager",
                    )
                },
            )
        )
        return "native-state"

    monkeypatch.setattr(cudagraph_utils, "prepare_inputs_to_capture", native_prepare)
    forwarded = []

    def native_capture(self, *, profile_only=False):
        forwarded.append(profile_only)
        max_descs = self.cudagraph_manager._max_full_descs_to_capture
        for desc in descs[:max_descs]:
            for _ in (True, False):
                assert (
                    cudagraph_utils.prepare_inputs_to_capture(
                        desc.num_reqs,
                        desc.num_tokens,
                        *sentinels[:5],
                        full_cudagraph=True,
                        max_query_len=17,
                        pcp_manager=sentinels[5],
                    )
                    == "native-state"
                )
        if raise_in_native:
            raise RuntimeError("native capture failed")
        return 42

    monkeypatch.setattr(NPUModelRunner, "capture_model", native_capture)
    if raise_in_native:
        with pytest.raises(RuntimeError, match="native capture failed"):
            runner.capture_model(profile_only=profile_only)
    else:
        assert runner.capture_model(profile_only=profile_only) == 42
    assert forwarded == [profile_only]
    expected_shapes = [(1, 8), (1, 8), (2, 16), (2, 16)]
    if not profile_only:
        expected_shapes.extend([(3, 32), (3, 32)])
    assert len(prepare_calls) == len(expected_shapes)
    assert [(args[0], args[1]) for args, _ in prepare_calls] == expected_shapes
    assert all(args[2:] == tuple(sentinels[:5]) for args, _ in prepare_calls)
    assert all(
        kwargs
        == {
            "full_cudagraph": True,
            "max_query_len": 17,
            "pcp_manager": sentinels[5],
        }
        for _, kwargs in prepare_calls
    )
    expected_events = [
        (8, True, False),
        (8, False, True),
        (16, True, False),
        (16, False, True),
    ]
    if not profile_only:
        expected_events.extend([(32, True, False), (32, False, True)])
    assert events == ([] if async_dp else expected_events)
    assert cudagraph_utils.prepare_inputs_to_capture is native_prepare
    assert original_prepare is not native_prepare


@pytest.mark.parametrize("async_dp", [False, True])
@pytest.mark.parametrize("fail_replay", [False, True])
def test_replay_real_and_padded_metadata(  # long-test: native replay/context seam
    monkeypatch, async_dp, fail_replay
):
    runner = _runner(async_dp=async_dp)
    original_metadata = runner._afd_pending_metadata
    runner._afd_transaction_counter = 0
    runner.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    runner.build_capture_dp_metadata = lambda tokens: tokens
    sent = []
    runner.send_dp_metadata = lambda tokens, _slices: sent.append(tokens)
    emitted = []
    desc = cudagraph_utils.BatchExecutionDescriptor(
        CUDAGraphMode.FULL, num_tokens=8, num_reqs=8
    )

    def context():
        return SimpleNamespace(
            batch_descriptor=None,
            attn_metadata={},
            additional_kwargs={},
            ubatch_slices=None,
        )

    class Manager:
        def run_fullgraph(self, descriptor):
            update_context = context()
            runner.install_afd_metadata_on_forward_context(update_context)
            emitted.append(update_context.additional_kwargs["afd_metadata"])
            if fail_replay:
                raise RuntimeError("native replay failed")
            return "native-output"

    runner.cudagraph_manager = Manager()

    def native_execute(self, *args, **kwargs):
        assert should_skip_dp_coordination() is async_dp
        return self.cudagraph_manager.run_fullgraph(desc)

    monkeypatch.setattr(NPUModelRunner, "execute_model", native_execute)
    monkeypatch.setattr(npu_v2, "step_afd_npu_profiler", lambda _prof: None)
    expected = (
        pytest.raises(RuntimeError, match="native replay failed")
        if fail_replay
        else nullcontext()
    )
    with expected:
        assert (
            runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=5))
            == "native-output"
        )
    assert emitted[0].tokens_lens == [8]
    assert emitted[0].tokens_unpadded_lens == [5]
    assert sent == ([] if async_dp else [8])
    following = context()
    runner.install_afd_metadata_on_forward_context(following)
    assert following.additional_kwargs["afd_metadata"] is original_metadata
    assert not should_skip_dp_coordination()


@pytest.mark.parametrize("num_tokens", [0, 1, 7])
@pytest.mark.parametrize("dp_rank", [0, 1])
def test_async_execute_uses_native_local_dp_dispatch(monkeypatch, num_tokens, dp_rank):
    runner = _runner(async_dp=True)
    runner.afd_config.num_ffn_ranks = 1
    original_dispatch = native_v2.dispatch_cg_and_sync_dp

    monkeypatch.setattr(npu_v2, "step_afd_npu_profiler", lambda _prof: None)
    monkeypatch.setattr(
        dp_utils, "get_dp_group", lambda: SimpleNamespace(cpu_group=None)
    )

    def unexpected_collective(*args, **kwargs):
        pytest.fail("Async Attention must not coordinate with an idle DP replica")

    monkeypatch.setattr(dp_utils.dist, "all_reduce", unexpected_collective)

    def native_execute(self, scheduler_output, *args, **kwargs):
        assert native_v2.dispatch_cg_and_sync_dp is original_dispatch
        desc = cudagraph_utils.BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=int(num_tokens > 0),
        )
        return dp_utils.sync_cudagraph_and_dp_padding(
            None, desc, num_tokens, desc.num_reqs, None, 2, dp_rank
        )

    monkeypatch.setattr(NPUModelRunner, "execute_model", native_execute)
    desc, sync = runner.execute_model(
        SimpleNamespace(total_num_scheduled_tokens=num_tokens)
    )
    assert desc.num_tokens == num_tokens
    assert (sync is None) is (num_tokens == 0)
    assert not should_skip_dp_coordination()


@pytest.mark.parametrize(
    "counts,ffn_ranks,attention_tp,expected_counts,dp_rank,execution",
    [
        ((3, 7), 1, 1, [7, 7], 0, "eager"),
        ((7, 3), 1, 1, [7, 7], 1, "graph_miss"),
        ((0, 0), 1, 1, [0, 0], 1, "eager"),
        ((3, 7), 2, 1, [3, 7], 1, "peer_fallback"),
        ((3, 7, 5, 2), 2, 1, [5, 7, 5, 7], 0, "eager"),
        ((3, 7, 5, 2), 2, 1, [5, 7, 5, 7], 1, "graph_miss"),
        ((3, 7), 2, 2, [7, 7], 0, "peer_fallback"),
        ((3, 7, 5), 3, 2, [7, 7, 7], 2, "eager"),
    ],
)
def test_camp2p_dispatch_pads_many_to_one_before_native_inputs(
    monkeypatch, counts, dp_rank, ffn_ranks, attention_tp, expected_counts, execution
):  # long-test: native dispatch reduction, padding and graph fallback form one seam
    runner = _runner()
    dp_size = len(counts)
    runner.afd_config.num_attention_ranks = dp_size * attention_tp
    runner.afd_config.num_ffn_ranks = ffn_ranks
    manager = None
    if execution != "eager":
        runner.vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL

        def dispatch(num_reqs, num_tokens, uniform_token_count, **kwargs):
            mode = (
                CUDAGraphMode.NONE
                if execution == "graph_miss" or dp_rank == 0
                else CUDAGraphMode.FULL
            )
            return cudagraph_utils.BatchExecutionDescriptor(mode, num_tokens, num_reqs)

        def run_fullgraph(desc):
            pytest.fail("eager fallback must not replay a graph")

        manager = SimpleNamespace(dispatch=dispatch, run_fullgraph=run_fullgraph)
        runner.cudagraph_manager = manager
    monkeypatch.setattr(npu_v2, "step_afd_npu_profiler", lambda _prof: None)
    monkeypatch.setattr(dp_utils, "should_skip_dp_coordination", lambda: False)
    reductions = []

    def all_reduce(tensor):
        reductions.append(tensor)
        tensor[0] = torch.tensor(counts, dtype=torch.int32)
        tensor[1].fill_(
            CUDAGraphMode.FULL.value
            if execution == "peer_fallback"
            else CUDAGraphMode.NONE.value
        )
        tensor[1][0] = CUDAGraphMode.NONE.value
        tensor[5].fill_(1)

    monkeypatch.setattr(
        dp_utils, "get_dp_group", lambda: SimpleNamespace(cpu_all_reduce_=all_reduce)
    )
    original_dispatch = native_v2.dispatch_cg_and_sync_dp

    def native_execute(self, *args, **kwargs):
        desc, sync = native_v2.dispatch_cg_and_sync_dp(
            manager,
            1,
            counts[dp_rank],
            None,
            dp_size,
            dp_rank,
            need_eager=execution == "eager",
        )
        assert desc.num_tokens == expected_counts[dp_rank]
        assert desc.num_reqs == (0 if max(counts) == 0 else 1)
        assert desc.cg_mode == CUDAGraphMode.NONE
        if max(counts) == 0:
            assert sync is None
        else:
            assert sync.num_tokens_across_dp.tolist() == expected_counts
            assert sync.eager
        return "native-result"

    monkeypatch.setattr(NPUModelRunner, "execute_model", native_execute)
    assert (
        runner.execute_model(
            SimpleNamespace(total_num_scheduled_tokens=counts[dp_rank]),
            dummy_run=counts[dp_rank] == 1,
        )
        == "native-result"
    )
    assert len(reductions) == 1
    assert reductions[0][0].tolist() == list(counts)
    assert native_v2.dispatch_cg_and_sync_dp is original_dispatch


def _ascend_batch(real=5, padded=8):
    buffers = AscendInputBuffers(2, padded, torch.device("cpu"))
    batch = AscendInputBatch.make_dummy(1, real, buffers)
    batch.num_tokens_after_padding = padded
    batch.input_ids = torch.arange(padded)
    batch.positions = torch.arange(padded)
    batch.is_padding = torch.arange(padded) >= real
    batch.seq_lens += 12
    batch.seq_lens_cpu_upper_bound += 12
    batch.seq_lens_np = np.array([real + 12], dtype=np.int32)
    return batch


@pytest.mark.parametrize("real", [2, 5, 7])
def test_native_slices_keep_exact_ascend_lengths_and_padding(real, monkeypatch):
    # make_dummy's RoPE initialization is unrelated to CPU input slicing.
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.input_batch.update_cos_sin", lambda _: None
    )
    batch = _ascend_batch(real)
    slices = ubatch_utils.create_ubatch_slices(batch, 2)
    original = ubatch_utils._slice_input_batch
    with patches.use_npu_input_batch_slicing():
        children = [
            ubatch_utils._slice_input_batch(
                batch,
                stage,
                torch.zeros(3, dtype=torch.int32),
                torch.zeros(2, dtype=torch.int32),
            )
            for stage in slices
        ]
    assert ubatch_utils._slice_input_batch is original
    assert all(isinstance(child, AscendInputBatch) for child in children)
    assert [child.num_tokens_after_padding for child in children] == [4, 4]
    assert [child.num_tokens for child in children] == [min(real, 4), max(0, real - 4)]
    assert children[0].seq_lens_np.tolist() == [12 + min(real, 4)]
    assert children[1].seq_lens_np.tolist() == [12 + real]
    assert children[1].query_start_loc_np.tolist() == [0, max(0, real - 4)]
    assert all(
        child.is_dummy and child.attn_state == batch.attn_state for child in children
    )
    assert batch.seq_lens_np.tolist() == [12 + real]
    assert children[0].seq_lens_np is not children[1].seq_lens_np


@pytest.mark.parametrize("real", [2, 5])
def test_full_graph_prepares_metadata_for_padded_tail_stage(
    real, monkeypatch
):  # long-test: both native child stages must expose actual and padded lengths
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.input_batch.update_cos_sin", lambda _: None
    )
    batch = _ascend_batch(real)
    slices = ubatch_utils.create_ubatch_slices(batch, 2)
    runner = object.__new__(npu_ubatch.NPUUBatchRunner)
    runner.stage_attn_groups = [object(), object()]
    runner.model_state = SimpleNamespace(max_model_len=128)
    runner.parallel_config = object()
    runner.vllm_config = SimpleNamespace(
        additional_config={},
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )
    runner._shares_mla_block_tables = True
    runner._varlen_prefill_graphs = False
    runner._stage_rope_buffers = [{}, {}]
    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        return {"layer": object()}

    def unexpected_state(*args):
        pytest.fail("FULL must retain the parent's native decode state")

    monkeypatch.setattr(npu_ubatch, "build_attn_metadata", build)
    monkeypatch.setattr(npu_ubatch, "build_attn_state", unexpected_state)
    monkeypatch.setattr(
        npu_ubatch,
        "materialize_attention_metadata_by_layer",
        lambda *a, **kw: None,
    )
    with patches.use_npu_input_batch_slicing():
        for stage_index, stage in enumerate(slices):
            child = ubatch_utils._slice_input_batch(
                batch,
                stage,
                torch.zeros(3, dtype=torch.int32),
                torch.zeros(2, dtype=torch.int32),
            )
            metadata = runner._prepare_attn(
                child,
                CUDAGraphMode.FULL,
                (torch.ones(1, 2),),
                torch.full((1, 4), -1),
                [],
                None,
                ubatch_idx=stage_index,
            )
            assert metadata is not None
    assert [call["num_actual_tokens"] for call in calls] == [
        min(real, 4),
        max(0, real - 4),
    ]
    assert [call["num_input_tokens"] for call in calls] == [4, 4]
    assert [call["num_tokens"] for call in calls] == [4, 4]
    assert all(call["attn_state"] == batch.attn_state for call in calls)
    assert all(not call["for_cudagraph_capture"] for call in calls)


def test_stage_prepare_uses_independent_builders_and_detaches_cache(
    monkeypatch,
):  # long-test: two native builders must not share mutable metadata or block tables
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.input_batch.update_cos_sin", lambda _: None
    )
    batch = _ascend_batch()
    runner = object.__new__(npu_ubatch.NPUUBatchRunner)
    runner.stage_attn_groups = [object(), object()]
    runner.model_state = SimpleNamespace(max_model_len=128)
    runner.parallel_config = object()
    runner.vllm_config = SimpleNamespace(additional_config={})
    runner._shares_mla_block_tables = False
    runner._varlen_prefill_graphs = False
    runner._stage_block_tables = [None, None]
    runner.ubatch_seq_lens = [torch.empty(2), torch.empty(2)]
    calls = []
    reusable = torch.empty(5)

    def build(**kwargs):
        calls.append(kwargs)
        reusable.fill_(len(calls))
        kwargs["block_tables"][0].zero_()
        return {"layer": SimpleNamespace(cos=reusable)}

    def materialize(metadata, positions, count):
        assert positions is batch.positions and count == batch.num_tokens
        metadata["layer"].cos = metadata["layer"].cos.clone()

    monkeypatch.setattr(npu_ubatch, "build_attn_metadata", build)
    monkeypatch.setattr(npu_ubatch, "build_attn_state", lambda *args: "child-state")
    monkeypatch.setattr(
        npu_ubatch, "materialize_attention_metadata_by_layer", materialize
    )
    table = torch.ones((1, 2))
    metadata = [
        runner._prepare_attn(
            batch,
            CUDAGraphMode.NONE,
            (table,),
            torch.empty(1, 8),
            [],
            None,
            ubatch_idx=i,
        )
        for i in range(2)
    ]
    assert [call["attn_groups"] for call in calls] == runner.stage_attn_groups
    assert all(call["attn_state"] == "child-state" for call in calls)
    assert metadata[0]["layer"].cos.tolist() == [1] * 5
    assert metadata[1]["layer"].cos.tolist() == [2] * 5
    assert table.tolist() == [[1, 1]]
    assert len(calls) == 2
    assert (
        runner._prepare_attn(
            SimpleNamespace(num_tokens=0),
            CUDAGraphMode.NONE,
            (),
            None,
            [],
            None,
            ubatch_idx=1,
        )
        is None
    )


def test_native_child_contexts_preserve_dp_and_own_ascend_kwargs(monkeypatch):
    runner = object.__new__(npu_ubatch.NPUUBatchRunner)
    runner.vllm_config = SimpleNamespace(additional_config={})
    slices = [
        SimpleNamespace(num_tokens=4, token_slice=slice(0, 4)),
        SimpleNamespace(num_tokens=4, token_slice=slice(4, 8)),
    ]
    dp = [object(), object()]
    contexts = [
        SimpleNamespace(attn_metadata={"stage": i}, dp_metadata=dp[i]) for i in range(2)
    ]
    contexts[1].attn_metadata = None
    monkeypatch.setattr(
        ubatch_utils.UBatchRunner, "_make_forward_contexts", lambda *args: contexts
    )
    shared_mask = torch.ones(4, dtype=torch.bool)
    monkeypatch.setattr(
        npu_ubatch.current_platform,
        "set_additional_forward_context",
        lambda *args, **kwargs: {
            "mc2_mask": shared_mask,
            "num_tokens": kwargs["num_tokens"],
        },
    )
    result = runner._make_forward_contexts(slices, [], [], [])
    assert result == contexts
    assert [ctx.dp_metadata for ctx in contexts] == dp
    assert contexts[1].attn_metadata is None
    from afd_plugin.connectors.npu.camp2p.connector import _get_group_ep

    assert [
        _get_group_ep(getattr(ctx, "ubatch_idx", 0), "stage0", "stage1", "")
        for ctx in contexts
    ] == ["stage0", "stage1"]
    assert contexts[1].additional_kwargs["num_tokens"] == 4
    assert contexts[1].additional_kwargs["dbo_enabled"]
    assert [ctx.additional_kwargs["ubatch_idx"] for ctx in contexts] == [0, 1]
    assert [ctx.additional_kwargs["afd_parent_rows"] for ctx in contexts] == [8, 8]
    contexts[1].additional_kwargs["mc2_mask"].zero_()
    assert contexts[0].additional_kwargs["mc2_mask"].all()


@pytest.mark.parametrize(
    "actual,padded",
    [
        (8, 8),
        (9, 9),
        (127, 128),
        (128, 128),
        (129, 129),
        (5, 10),
        (2048, 2048),
        (2049, 2049),
    ],
)
def test_native_child_contexts_publish_the_unsplit_padded_parent_rows(
    monkeypatch, actual, padded
):
    batch = _ascend_batch(actual, padded)
    slices = ubatch_utils.create_ubatch_slices(batch, 2)
    contexts = [
        SimpleNamespace(attn_metadata={"stage": stage_idx}, dp_metadata=object())
        for stage_idx in range(2)
    ]
    runner = object.__new__(npu_ubatch.NPUUBatchRunner)
    runner.vllm_config = SimpleNamespace(additional_config={})
    monkeypatch.setattr(
        ubatch_utils.UBatchRunner,
        "_make_forward_contexts",
        lambda *args: contexts,
    )
    monkeypatch.setattr(
        npu_ubatch.current_platform,
        "set_additional_forward_context",
        lambda *args, **kwargs: {"num_tokens": kwargs["num_tokens"]},
    )

    returned = runner._make_forward_contexts(slices, [], [], [])

    assert returned == contexts
    assert [ctx.additional_kwargs["num_tokens"] for ctx in contexts] == [
        stage.num_tokens for stage in slices
    ]
    assert [ctx.additional_kwargs["afd_parent_rows"] for ctx in contexts] == [
        padded,
        padded,
    ]


@pytest.mark.parametrize(
    "spans,expected",
    [
        ([slice(0, 4), slice(4, 8)], 8),
        ([slice(0, 7), slice(7, 9)], 9),
        ([slice(0, 8), slice(8, 8)], 8),
    ],
)
def test_generic_children_recover_the_padded_parent_extent(spans, expected):
    stages = [SimpleNamespace(token_slice=span) for span in spans]
    assert _parent_rows_from_slices(stages) == expected


@pytest.mark.parametrize(
    "spans",
    [
        [],
        [slice(1, 4)],
        [slice(0, 4), slice(5, 8)],
        [slice(0, 4), slice(3, 8)],
        [slice(0, 8, 2)],
    ],
)
def test_generic_children_reject_incomplete_or_ambiguous_parent_coverage(spans):
    stages = [SimpleNamespace(token_slice=span) for span in spans]
    with pytest.raises(ValueError, match="contiguous|at least one"):
        _parent_rows_from_slices(stages)


@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("tokens,threshold,expected", [(1, 2, 1), (7, 2, 2), (7, 8, 1)])
def test_async_dbo_dispatch_preserves_thresholds_and_falls_back_locally(
    monkeypatch, dp_size, tokens, threshold, expected
):  # long-test: prefill/decode threshold decisions preserve native DP agreement
    from vllm.v1.worker.dp_utils import skip_dp_coordination

    parallel = SimpleNamespace(
        use_ubatching=True,
        enable_dbo=True,
        enable_fault_tolerance=False,
        num_ubatches=2,
        dbo_decode_token_threshold=threshold,
        dbo_prefill_token_threshold=threshold,
    )
    monkeypatch.setattr(
        dp_utils, "get_dp_group", lambda: pytest.fail("Async DP collective")
    )
    native = native_v2.dispatch_cg_and_sync_dp
    with (
        skip_dp_coordination(),
        patches.use_async_cam_dbo_dispatch(),
    ):
        desc, sync = native_v2.dispatch_cg_and_sync_dp(
            None,
            tokens,
            tokens,
            1,
            dp_size,
            dp_size - 1,
            need_eager=True,
            parallel_config=parallel,
            allow_ubatching=True,
            uniform_decode=True,
        )
        assert desc.num_ubatches == expected
        if dp_size == 1:
            assert sync is None
        else:
            assert sync.num_tokens_across_dp.tolist() == [tokens, tokens]
        # Native slicing also supports one request straddling both microbatches.
        desc, _ = native_v2.dispatch_cg_and_sync_dp(
            None,
            1,
            7,
            None,
            dp_size,
            0,
            need_eager=True,
            parallel_config=parallel,
            allow_ubatching=True,
        )
        assert desc.num_ubatches == (2 if threshold <= 7 else 1)
    assert native_v2.dispatch_cg_and_sync_dp is native


def test_async_native_children_keep_request_prefix_and_parent_padding(monkeypatch):

    monkeypatch.setattr(
        "vllm_ascend.worker.v2.input_batch.update_cos_sin", lambda _: None
    )
    buffers = AscendInputBuffers(2, 8, torch.device("cpu"))
    batch = AscendInputBatch.make_dummy(2, 7, buffers)
    batch.num_tokens_after_padding = 8
    batch.input_ids = torch.arange(8)
    batch.positions = torch.arange(8)
    batch.num_scheduled_tokens = np.array([3, 4], dtype=np.int32)
    batch.query_start_loc_np = np.array([0, 3, 7], dtype=np.int32)
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.seq_lens.copy_(torch.tensor([15, 24]))
    batch.seq_lens_cpu_upper_bound.copy_(torch.tensor([15, 24]))
    batch.seq_lens_np = np.array([15, 24], dtype=np.int32)
    boundary = 4
    native_plan = ubatch_utils.create_ubatch_slices
    with patches.use_npu_input_batch_slicing():
        slices = ubatch_utils.create_ubatch_slices(batch, 2)
        children = [
            ubatch_utils._slice_input_batch(
                batch,
                stage,
                torch.zeros(3, dtype=torch.int32),
                torch.zeros(2, dtype=torch.int32),
            )
            for stage in slices
        ]
    assert ubatch_utils.create_ubatch_slices is native_plan
    assert [stage.token_slice for stage in slices] == [
        slice(0, boundary),
        slice(boundary, 8),
    ]
    assert [child.num_tokens for child in children] == [boundary, 7 - boundary]
    assert [child.positions.tolist() for child in children] == [
        list(range(boundary)),
        list(range(boundary, 8)),
    ]
    assert children[0].seq_lens_np.tolist() == [15, 21]
    assert children[1].seq_lens_np.tolist() == [24]
    assert children[1].query_start_loc_np.tolist() == [0, 7 - boundary]
    assert batch.seq_lens_np.tolist() == [15, 24]


@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("async_dp", [False, True])
def test_native_factory_allows_local_async_dbo_only(monkeypatch, dp_size, async_dp):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            use_ubatching=True, enable_dbo=True, data_parallel_size=dp_size
        ),
        additional_config={
            "afd": {
                "connector": "CAMAsyncAFDConnector"
                if async_dp
                else "CAMP2pAFDConnector",
                "role": "attention",
                "async_dp": async_dp,
            }
        },
    )
    created = []
    instance = object()

    def build(*args, **kwargs):
        created.append((args, kwargs))
        return instance

    monkeypatch.setattr(npu_ubatch, "NPUUBatchRunner", build)
    with patches.use_npu_ubatch_factory(SimpleNamespace(kernel_block_sizes=[128])):
        result = native_v2.maybe_build_ubatch_runner(config, None, None, [], None, 2)
    assert (result is instance) is (async_dp or dp_size > 1)
    assert len(created) == int(async_dp or dp_size > 1)


@pytest.mark.parametrize("dp_size", [1, 2])
def test_async_native_context_creation_without_sp(monkeypatch, dp_size):
    runner = object.__new__(npu_ubatch.NPUUBatchRunner)
    runner.parallel_config = SimpleNamespace(
        data_parallel_size=dp_size,
        data_parallel_rank=0,
        use_sequence_parallel_moe=False,
        is_moe_model=True,
        enable_dbo=True,
    )
    runner.vllm_config = SimpleNamespace(
        additional_config={
            "afd": {
                "role": "attention",
                "async": True,
                "connector": "CAMAsyncAFDConnector",
            }
        },
        parallel_config=runner.parallel_config,
        compilation_config=SimpleNamespace(
            fast_moe_cold_start=False, static_forward_context={}
        ),
    )
    monkeypatch.setattr(
        npu_ubatch.current_platform,
        "set_additional_forward_context",
        lambda *a, **k: {},
    )
    native_metadata = ubatch_utils.DPMetadata
    contexts = runner._make_forward_contexts(
        [
            SimpleNamespace(num_tokens=3, token_slice=slice(0, 3)),
            SimpleNamespace(num_tokens=3, token_slice=slice(3, 6)),
        ],
        [None, None],
        [{}, {}],
        [None, None],
    )
    assert all(ctx.dp_metadata is None for ctx in contexts)
    assert [ctx.additional_kwargs["ubatch_idx"] for ctx in contexts] == [0, 1]
    assert [ctx.additional_kwargs["afd_parent_rows"] for ctx in contexts] == [6, 6]
    assert ubatch_utils.DPMetadata is native_metadata


def test_scope_restores_native_bindings_after_failure():
    context = patches.ubatching.UBatchContext
    stream = patches.ubatching.current_stream
    runner_stream = patches.ubatch_utils.current_stream
    factory = patches.model_runner.maybe_build_ubatch_runner
    sm_control = patches.ubatch_utils.create_sm_control_context
    with (
        pytest.raises(RuntimeError, match="injected"),
        patches.use_npu_ubatch_factory(SimpleNamespace()),
        patches.use_npu_ubatch_contexts(),
    ):
        raise RuntimeError("injected")
    assert patches.ubatching.UBatchContext is context
    assert patches.ubatching.current_stream is stream
    assert patches.ubatch_utils.current_stream is runner_stream
    assert patches.model_runner.maybe_build_ubatch_runner is factory
    assert patches.ubatch_utils.create_sm_control_context is sm_control


def test_async_child_metadata_factory_restores_after_failure():
    native_metadata = ubatch_utils.DPMetadata
    with (
        pytest.raises(RuntimeError, match="injected"),
        patches.use_async_cam_child_dp_metadata(),
    ):
        raise RuntimeError("injected")
    assert ubatch_utils.DPMetadata is native_metadata


def _hybrid_runner(monkeypatch, receiver, calls):
    runner = _runner(async_dp=True, pd_role="da")
    runner.vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector="MooncakeHybridConnector"
    )
    runner.prof = None
    runner.connector.close = lambda: calls.append("cam")
    monkeypatch.setattr(NPUModelRunner, "shutdown", lambda _: calls.append("native"))
    monkeypatch.setattr(npu_v2, "ActiveKVConnector", SimpleNamespace)
    runner.kv_connector = SimpleNamespace(
        kv_connector=SimpleNamespace(
            connector_worker=SimpleNamespace(kv_recv_thread=receiver)
        )
    )

    def unregister():
        assert receiver.engine is None
        calls.append("unregister")

    monkeypatch.setattr(npu_v2.global_te, "unregister_buffer", unregister)
    return runner


@pytest.mark.parametrize("failure", [None, "join", "executor"])
def test_hybrid_receiver_drains_before_unregister(monkeypatch, failure):
    calls = []
    engine = object()

    def call(stage, wait=True):
        assert wait
        calls.append(stage)
        if stage == failure:
            raise RuntimeError(stage)

    receiver = SimpleNamespace(
        request_queue=SimpleNamespace(join=lambda: call("join")),
        executor=SimpleNamespace(shutdown=lambda wait: call("executor", wait)),
        engine=engine,
    )
    runner = _hybrid_runner(monkeypatch, receiver, calls)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            runner.shutdown()
        assert receiver.engine is engine
        assert calls == (
            ["cam", "join"] if failure == "join" else ["cam", "join", "executor"]
        )
        with pytest.raises(RuntimeError, match="incomplete"):
            runner.shutdown()
    else:
        runner.shutdown()
        runner.shutdown()
        assert calls == ["cam", "join", "executor", "unregister", "native"]


@pytest.mark.parametrize(
    "stall,name,daemon,child,backend,fatal",
    [
        ("queue", "VllmWorker-0", True, True, "mp", True),
        ("executor", "EngineCore_DP2", False, True, "uni", True),
        ("queue", "APIServer-0", True, True, "uni", False),
        ("executor", "MainProcess", False, False, "uni", False),
        ("queue", "VllmWorker-2", True, False, "mp", False),
        ("executor", "EngineCore_DP0", False, True, "mp", False),
    ],
)
def test_hybrid_receiver_stall_preserves_live_buffers(
    monkeypatch, capfd, stall, name, daemon, child, backend, fatal
):
    calls: list[str] = []
    engine = object()
    blocked, release, finished = Event(), Event(), Event()

    def wait_for_work(stage):
        if stage == stall:
            blocked.set()
            assert release.wait(timeout=5)
        if stage == "executor":
            finished.set()

    def fail_worker(code):
        assert blocked.wait(timeout=5)
        raise SystemExit(code)

    receiver = SimpleNamespace(
        request_queue=SimpleNamespace(join=lambda: wait_for_work("queue")),
        executor=SimpleNamespace(shutdown=lambda wait: wait_for_work("executor")),
        engine=engine,
    )
    runner = _hybrid_runner(monkeypatch, receiver, calls)
    runner.vllm_config.parallel_config.distributed_executor_backend = backend
    processes = SimpleNamespace(
        current_process=lambda: SimpleNamespace(name=name, daemon=daemon),
        parent_process=lambda: object() if child else None,
    )
    monkeypatch.setattr(npu_v2, "mp", processes)
    monkeypatch.setattr(npu_v2, "_exit", fail_worker)
    monkeypatch.setattr(npu_v2, "_HYBRID_DRAIN_TIMEOUT_S", 0)
    try:
        if fatal:
            with pytest.raises(SystemExit) as exit_info:
                runner.shutdown()
            assert exit_info.value.code == 70
            assert "Hybrid KV drain timed out" in capfd.readouterr().err
        else:
            with pytest.raises(TimeoutError, match="Hybrid KV drain timed out"):
                runner.shutdown()
    finally:
        release.set()
    assert finished.wait(timeout=5)
    assert receiver.engine is engine
    assert calls == ["cam"]
