# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""V4.1 replay and sampling contracts. Only CPU tensors are used."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_ascend")

from afd_plugin.compat.npu.forward_context import get_afd_parent_rows  # noqa: E402
from afd_plugin.model_executor.models.npu import v41_state as state  # noqa: E402
from afd_plugin.model_executor.models.npu.v41_numeric_policy import (  # noqa: E402
    V41NumericPolicy,
)


class _HostReplay(state.AFDDeepseekV41ReplayState):
    # Stop at the boundary where Ascend would launch the gather kernel.
    def _prepare_compact_replay(self, inputs, plan):
        self.layers.num_padded_rows = plan.num_tokens


def _make_replay():
    value = object.__new__(_HostReplay)
    value.empty_tail = False
    value.layers = SimpleNamespace(window=4)
    value.slots = ()
    value.keeps_rows = np.array([False, True, False, False, False])
    return value


@pytest.fixture
def replay():
    return _make_replay()


def _install_native_replay_context(monkeypatch, *, outer, inner, dbo, stage=None):
    from vllm import forward_context
    from vllm.v1.worker import ubatching

    current = outer
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: current)

    @contextmanager
    def native_context(self):
        nonlocal current
        current = inner
        try:
            yield
        finally:
            current = outer

    monkeypatch.setattr(state.DecoderReplayState, "forward_context", native_context)
    monkeypatch.setattr(ubatching, "dbo_enabled", lambda: dbo)
    if stage is None:
        return
    idx, contexts = stage
    monkeypatch.setattr(ubatching, "dbo_current_ubatch_id", lambda: idx)
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", contexts)


@pytest.mark.parametrize("parent, kept", [(4096, 128), (256, 4), (128, 32)])
@pytest.mark.parametrize("dbo", [False, True])
def test_compact_replay_preserves_parent_rows(replay, monkeypatch, parent, kept, dbo):
    from vllm import forward_context
    from vllm.v1.worker import ubatching

    # The input to prepare is a child for DBO and the whole batch otherwise.
    width = parent // 2 if dbo else parent
    outer = SimpleNamespace(
        additional_kwargs={"afd_metadata": object()}, no_compile_layers={}
    )
    if dbo:
        outer.additional_kwargs["afd_parent_rows"] = parent
    inner = SimpleNamespace(additional_kwargs={})
    stage = SimpleNamespace(forward_context=outer)
    monkeypatch.setattr(ubatching, "dbo_enabled", lambda: dbo)
    monkeypatch.setattr(ubatching, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", [stage])
    current = outer
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: current)

    @contextmanager
    def native_context(self):
        nonlocal current
        current = inner
        try:
            yield
        finally:
            current = outer

    monkeypatch.setattr(state.DecoderReplayState, "forward_context", native_context)
    replay.parent_starts = np.array([parent - kept])
    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=1,
        idx_mapping_np=np.array([0]),
        seq_lens_np=np.array([parent]),
        query_start_loc_np=np.array([0, width]),
        num_tokens_after_padding=width,
    )
    replay.prepare(
        SimpleNamespace(batch=batch, pcp_context=None), state.CUDAGraphMode.NONE
    )
    with replay.forward_context():
        active = forward_context.get_forward_context()
        assert active.additional_kwargs["afd_parent_rows"] == parent
        assert active.additional_kwargs["afd_valid_rows"] == min(width, kept)
        if dbo:
            assert stage.forward_context is active
    assert stage.forward_context is outer


def test_suffix_uses_request_slots_and_keeps_short_or_cached_rows(replay):
    # Slot 4 spans two stages with a 12-token computed prefix.
    batch = SimpleNamespace(
        num_reqs=4,
        idx_mapping_np=np.array([4, 1, 3, 0]),
        seq_lens_np=np.array([20, 16, 13, 30]),
        num_scheduled_tokens=np.array([8, 8, 4, 1]),
        is_prefilling_np=np.array([True, True, True, False]),
    )
    assert replay.stage_replay_starts(batch).tolist() == [0, 0, 0, 0, 16]


def test_dp_only_suffix_survives_a_split_and_slot_reuse(replay):
    parent = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([4]),
        is_prefilling_np=np.array([True]),
        num_scheduled_tokens=np.array([8]),
        seq_lens_np=np.array([20]),
    )
    replay.parent_starts = replay.stage_replay_starts(parent)
    for end, width, expected in [(15, 3, 0), (20, 5, 4)]:
        child = SimpleNamespace(
            num_reqs=1,
            idx_mapping_np=parent.idx_mapping_np,
            is_dummy=False,
            seq_lens_np=np.array([end]),
            query_start_loc_np=np.array([0, width]),
            num_tokens_after_padding=width,
        )
        replay.prepare(
            SimpleNamespace(batch=child, pcp_context=None), state.CUDAGraphMode.NONE
        )
        assert replay.num_actual_tokens == expected
        assert replay.empty_tail is (expected == 0)
    # A new request can reuse the slot. Its decode must not inherit the suffix.
    parent.is_prefilling_np[:] = False
    parent.num_scheduled_tokens[:] = 1
    parent.seq_lens_np[:] = 2
    assert replay.stage_replay_starts(parent).tolist() == [0] * 5


@pytest.mark.parametrize(
    "group_end, local_end, skipped, valid",
    [(16, 16, True, 0), (18, 16, False, 0), (20, 20, False, 2)],
)
def test_only_a_globally_empty_pcp_tail_can_skip(
    replay, group_end, local_end, skipped, valid
):
    def batch(end, width):
        return SimpleNamespace(
            is_dummy=False,
            num_reqs=1,
            idx_mapping_np=np.array([4]),
            seq_lens_np=np.array([end]),
            query_start_loc_np=np.array([0, width]),
            num_tokens_after_padding=width,
        )

    replay.parent_starts = np.array([0, 0, 0, 0, 16])
    inputs = SimpleNamespace(
        batch=batch(local_end, 2),
        pcp_context=SimpleNamespace(global_batch=batch(group_end, 4)),
    )
    replay.prepare(inputs, state.CUDAGraphMode.NONE)
    assert replay.empty_tail is skipped
    assert replay.num_actual_tokens == valid
    assert replay.num_tokens == (0 if skipped else 2)
    assert replay.layers.num_padded_rows == (None if skipped else 2)


@pytest.fixture
def prepared_stages(monkeypatch):
    from afd_plugin.model_executor.models.npu import v41_ubatch as runner_module

    # Four rows per stage. Rank 0 owns 0,3 and rank 1 owns 1,2.
    def split(*_):
        return SimpleNamespace(
            num_reqs=1,
            seq_lens_np=np.array([4]),
            num_scheduled_tokens=np.array([4]),
            prefill_len_np=np.array([8]),
        )

    parts = [runner_module.UBatchSlice(slice(0, 1), slice(i, i + 4)) for i in (0, 4)]
    native = SimpleNamespace(
        create_ubatch_slices=lambda *_: parts,
        _slice_input_batch=split,
        UBatchState=runner_module.ubatch_utils.UBatchState,
    )
    monkeypatch.setattr(runner_module, "ubatch_utils", native)
    monkeypatch.setattr(runner_module, "build_attn_state", lambda *_: None)
    parent = SimpleNamespace(
        global_batch=SimpleNamespace(num_tokens_after_padding=8),
        build_attention_context=lambda *_: None,
    )
    local = SimpleNamespace(num_tokens=2, num_tokens_after_padding=2, is_padding=False)
    pcp = SimpleNamespace(
        partition_batch=lambda *_: local,
        prepare_attn=lambda *_: ((), ()),
        _local_gather_idx=torch.tensor([0, 3]),
        _hidden_restore_idx=torch.tensor([0, 2, 3, 1]),
    )
    actions = []
    layers = SimpleNamespace(write_batch_kv=lambda *_: actions.append("KV"))
    model = SimpleNamespace(
        decoder_replay_layer_name="tail",
        decoder_replay_start=21,
        end_layer=40,
        aux_hidden_state_layers=(),
    )

    class HostRunner(runner_module.DeepseekV41UBatchRunner):
        def _make_forward_contexts(self, *args):
            return [
                SimpleNamespace(additional_kwargs={}, no_compile_layers={})
                for _ in parts
            ]

    runner = object.__new__(HostRunner)
    runner.model_state = SimpleNamespace(
        pcp_manager=parent,
        decoder_replay_state=None,
        model=SimpleNamespace(language_model=SimpleNamespace(model=model)),
    )
    runner.num_ubatches = 2
    runner.stages = [
        SimpleNamespace(
            pcp_manager=pcp,
            prepare_attn=lambda *_args, **_kwargs: {},
            decoder_replay_state=SimpleNamespace(empty_tail=empty, layers=layers),
        )
        for empty in (True, False)
    ]
    runner.ubatch_query_start_loc = runner.ubatch_seq_lens = (None, None)
    runner._varlen_prefill_graphs = False
    runner.vllm_config = None
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.stage_attn_groups = ((), ())
    runner.layer_maps = ({"tail": "normal"}, {"tail": "normal"})
    batch = runner.prepare(
        SimpleNamespace(is_dummy=False, num_tokens_after_padding=8),
        (),
        None,
        SimpleNamespace(cg_mode=state.CUDAGraphMode.NONE),
    )
    return batch.forward_contexts, runner.sampling_restore, actions


def _prepare_shared_runner(
    monkeypatch,
    *,
    actual_rows: tuple[int, int],
    widths: tuple[int, int],
    graph_mode=None,
    for_capture: bool = False,
    uniform_token_count: int | None = None,
    attn_groups=None,
    padded_reqs: int = 1,
):
    from afd_plugin.model_executor.models.npu import v41_ubatch as runner_module
    from afd_plugin.v1.worker.npu import ubatch_runner as npu_module

    padded = sum(widths)
    actual_total = sum(actual_rows)
    parts = []
    start = 0
    for width in widths:
        parts.append(
            runner_module.UBatchSlice(
                slice(0, 1),
                slice(start, start + width),
            )
        )
        start += width

    def split(_batch, part, qsl_buf, seq_buf, *_args):
        index = next(i for i, candidate in enumerate(parts) if candidate is part)
        width = widths[index]
        actual = actual_rows[index]
        # Native slicing rebases qsl/seq_lens into the persistent buffers.
        qsl_buf[:2].copy_(torch.tensor([0, actual], dtype=torch.int32))
        seq_buf[:1].copy_(torch.tensor([actual_total], dtype=torch.int32))
        return SimpleNamespace(
            is_dummy=False,
            num_reqs=1,
            num_reqs_after_padding=padded_reqs,
            idx_mapping_np=np.array([0], dtype=np.int32),
            is_prefilling_np=np.array([True]),
            num_scheduled_tokens=np.array([actual], dtype=np.int32),
            seq_lens_np=np.array([actual_total], dtype=np.int32),
            seq_lens_cpu_upper_bound=torch.tensor([actual_total], dtype=torch.int32),
            prefill_len_np=np.array([actual_total], dtype=np.int32),
            query_start_loc=qsl_buf[:2],
            query_start_loc_np=np.array([0, actual], dtype=np.int32),
            seq_lens=seq_buf[:1],
            positions=torch.arange(width, dtype=torch.int64),
            num_tokens=actual,
            num_tokens_after_padding=width,
            is_padding=torch.arange(width) >= actual,
        )

    native_utils = runner_module.ubatch_utils
    monkeypatch.setattr(
        runner_module,
        "ubatch_utils",
        SimpleNamespace(
            create_ubatch_slices=lambda *_: parts,
            _slice_input_batch=split,
            UBatchState=native_utils.UBatchState,
        ),
    )
    monkeypatch.setattr(runner_module, "build_attn_state", lambda *_: None)
    monkeypatch.setattr(runner_module, "build_slot_mappings_by_layer", lambda *_: {})

    master = _make_replay()
    replays = [_make_replay(), _make_replay()]
    model = SimpleNamespace(
        decoder_replay_layer_name="tail",
        decoder_replay_start=21,
        end_layer=40,
        aux_hidden_state_layers=(),
    )
    prepare_calls = [[], []]
    builder_flags = [[], []]
    stages = []
    for index, replay_state in enumerate(replays):

        def prepare_attn(*args, _index=index, **kwargs):
            prepare_calls[_index].append((args, kwargs))
            builder_flags[_index].append(
                [
                    getattr(builder, "_device_metadata_in_graph", "missing")
                    for cache_group in runner.stage_attn_groups[_index]
                    for group in cache_group
                    for builder in group.metadata_builders
                ]
            )
            return {}

        stages.append(
            SimpleNamespace(
                pcp_manager=None,
                prepare_attn=prepare_attn,
                decoder_replay_state=replay_state,
            )
        )

    def make_contexts(self, *args):
        return [
            SimpleNamespace(
                attn_metadata={"stage": index},
                dp_metadata=None,
                additional_kwargs={},
                no_compile_layers={},
            )
            for index in range(2)
        ]

    monkeypatch.setattr(
        npu_module.UBatchRunner,
        "_make_forward_contexts",
        make_contexts,
    )
    monkeypatch.setattr(npu_module, "uses_async_cam_dbo", lambda *_: False)
    monkeypatch.setattr(
        npu_module.current_platform,
        "set_additional_forward_context",
        lambda *args, **kwargs: {"num_tokens": kwargs["num_tokens"]},
    )

    runner = object.__new__(runner_module.DeepseekV41UBatchRunner)
    runner.model_state = SimpleNamespace(
        pcp_manager=None,
        decoder_replay_state=master,
        max_num_reqs=4,
        max_num_tokens=padded,
        model=SimpleNamespace(language_model=SimpleNamespace(model=model)),
    )
    runner.num_ubatches = 2
    runner.stages = stages
    runner._stage_block_tables = [None, None]
    runner._stage_rope_buffers = [{}, {}]
    runner.prepare_calls = prepare_calls
    runner.builder_flags = builder_flags
    # Request capacity 4: native UBatchRunner allocates max_num_reqs + 1
    # query offsets and max_num_reqs sequence lengths per stage.
    runner.ubatch_query_start_loc = [
        torch.zeros(5, dtype=torch.int32) for _ in range(2)
    ]
    runner.ubatch_seq_lens = [
        torch.zeros(4, dtype=torch.int32) for _ in range(2)
    ]
    runner._varlen_prefill_graphs = True
    runner.vllm_config = SimpleNamespace(additional_config={})
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.stage_attn_groups = attn_groups if attn_groups is not None else ((), ())
    runner.layer_maps = ({}, {})
    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        num_scheduled_tokens=np.array([actual_total], dtype=np.int32),
        seq_lens_np=np.array([actual_total], dtype=np.int32),
        num_tokens_after_padding=padded,
    )
    prepare_args = (
        batch,
        (torch.arange(8, dtype=torch.int32).reshape(4, 2),),
        torch.zeros((1, padded), dtype=torch.int64),
        SimpleNamespace(
            cg_mode=graph_mode or state.CUDAGraphMode.NONE,
            uniform_token_count=uniform_token_count,
            num_tokens=padded,
            num_reqs=1,
            num_ubatches=2,
        ),
    )
    runner.prepare_args = prepare_args
    prepared = runner.prepare(*prepare_args, for_capture=for_capture)
    return runner, prepared.forward_contexts, replays


def _assert_padded_stage(runner, actual_rows, widths):
    """Every stage publishes the full request capacity with zero-length tail.

    TND requires ``cu_seqlens_q[-1] == q.shape[0]``: the graph captures the
    padded query width, so the tail offsets end at that width. The rows
    between the live token count and the width belong to the first padding
    request, whose ``seq_lens`` is zero.
    """
    capacity = runner.ubatch_seq_lens[0].shape[0]
    for stage, actual in enumerate(actual_rows):
        batch = runner.local_batches[stage]
        width = widths[stage]
        assert batch.num_reqs == 1
        assert batch.num_reqs_after_padding == capacity
        assert batch.num_tokens == actual
        assert batch.num_tokens_after_padding == width
        assert batch.query_start_loc_np.tolist() == [0, actual] + [width] * (
            capacity - 1
        )
        assert batch.query_start_loc_np[-1] == width
        assert batch.seq_lens_np.tolist() == [sum(actual_rows)] + [0] * (
            capacity - 1
        )
        assert batch.is_prefilling_np.tolist() == [True] + [False] * (capacity - 1)
        # The published views keep the persistent buffer addresses.
        assert (
            batch.query_start_loc.data_ptr()
            == runner.ubatch_query_start_loc[stage].data_ptr()
        )
        assert batch.seq_lens.data_ptr() == runner.ubatch_seq_lens[stage].data_ptr()
        assert (
            runner.ubatch_query_start_loc[stage].tolist()
            == batch.query_start_loc_np.tolist()
        )
        assert runner.ubatch_seq_lens[stage].tolist() == batch.seq_lens_np.tolist()


def _assert_prepare_contract(runner, table_rows: int):
    for index, calls in enumerate(runner.prepare_calls):
        assert len(calls) == 1
        args, _kwargs = calls[0]
        table = args[2][0]
        persistent_table = runner._stage_block_tables[index][0]
        assert table.data_ptr() == persistent_table.data_ptr()
        assert table.shape == (table_rows, 2)
        assert not table[1:].any()


def test_v41_full_capture_pads_stage_requests_to_capacity(monkeypatch):
    runner, contexts, _ = _prepare_shared_runner(
        monkeypatch,
        actual_rows=(128, 61),
        widths=(128, 128),
        graph_mode=state.CUDAGraphMode.FULL,
        for_capture=True,
    )

    assert [context.additional_kwargs["afd_valid_rows"] for context in contexts] == [
        128,
        61,
    ]
    _assert_padded_stage(runner, (128, 61), (128, 128))
    _assert_prepare_contract(runner, table_rows=4)
    assert runner.builder_flags == [[[]], [[]]]


def test_v41_full_replay_pads_stage_requests_to_capacity(monkeypatch):
    runner, contexts, _ = _prepare_shared_runner(
        monkeypatch,
        actual_rows=(128, 61),
        widths=(128, 128),
        graph_mode=state.CUDAGraphMode.FULL,
        for_capture=False,
    )

    assert [context.additional_kwargs["afd_valid_rows"] for context in contexts] == [
        128,
        61,
    ]
    _assert_padded_stage(runner, (128, 61), (128, 128))
    _assert_prepare_contract(runner, table_rows=4)


def test_v41_full_capture_and_replay_share_persistent_stage_buffers(monkeypatch):
    """Replay must publish the exact storage the capture recorded."""
    rope_calls = []
    from afd_plugin.model_executor.models.npu import v41_ubatch as runner_module

    def record_rope(meta, positions, num_input_tokens, *, rope_buffers, rope_capacity):
        rope_calls.append((id(rope_buffers), num_input_tokens, rope_capacity))

    monkeypatch.setattr(runner_module, "materialize_attention_metadata_by_layer", record_rope)
    runner, _contexts, _replays = _prepare_shared_runner(
        monkeypatch,
        actual_rows=(128, 61),
        widths=(128, 128),
        graph_mode=state.CUDAGraphMode.FULL,
        for_capture=True,
    )
    capture_rope = list(rope_calls)
    capture_ptrs = [
        (
            args[0].query_start_loc.data_ptr(),
            args[0].seq_lens.data_ptr(),
            args[2][0].data_ptr(),
        )
        for calls in runner.prepare_calls
        for args, _kwargs in calls
    ]

    rope_calls.clear()
    runner.prepare(*runner.prepare_args, for_capture=False)
    replay_rope = list(rope_calls)
    replay_ptrs = [
        (
            args[0].query_start_loc.data_ptr(),
            args[0].seq_lens.data_ptr(),
            args[2][0].data_ptr(),
        )
        for calls in runner.prepare_calls
        for args, _kwargs in calls[1:]
    ]

    assert replay_ptrs == capture_ptrs
    assert capture_rope == replay_rope == [
        (id(runner._stage_rope_buffers[0]), 128, 256),
        (id(runner._stage_rope_buffers[1]), 128, 256),
    ]
    _assert_padded_stage(runner, (128, 61), (128, 128))


def test_v41_full_prepare_sizes_smla_metadata_by_padded_tokens(monkeypatch):
    """The in-graph smla contract is published for the build and restored."""
    from afd_plugin.model_executor.models.npu import v41_ubatch as runner_module

    class Builder:
        def __init__(self, flag):
            self._device_metadata_in_graph = flag

    class Group:
        def __init__(self, *builders):
            self.metadata_builders = list(builders)

    decode_builder = Builder(False)
    swa_builder = Builder(False)
    unflagged = SimpleNamespace()
    # stage_attn_groups[stage] is list[cache_group] of list[AttentionGroup].
    groups = (
        [[Group(decode_builder)]],
        [[Group(swa_builder, unflagged)]],
    )
    runner, _contexts, _replays = _prepare_shared_runner(
        monkeypatch,
        actual_rows=(128, 61),
        widths=(128, 128),
        graph_mode=state.CUDAGraphMode.FULL,
        for_capture=False,
        attn_groups=groups,
    )
    assert runner.builder_flags == [[[True]], [[True, "missing"]]]
    assert decode_builder._device_metadata_in_graph is False
    assert swa_builder._device_metadata_in_graph is False
    assert not hasattr(unflagged, "_device_metadata_in_graph")

    # Restores the previous value even when a build raises; other stages
    # are not touched.
    swa_builder._device_metadata_in_graph = True
    with pytest.raises(RuntimeError, match="boom"):
        with runner._padded_smla_metadata(1):
            assert swa_builder._device_metadata_in_graph is True
            assert decode_builder._device_metadata_in_graph is False
            raise RuntimeError("boom")
    assert decode_builder._device_metadata_in_graph is False
    assert swa_builder._device_metadata_in_graph is True
    assert not hasattr(unflagged, "_device_metadata_in_graph")


def test_v41_full_rejects_stage_requests_above_capacity(monkeypatch):
    with pytest.raises(ValueError, match="request metadata capacity"):
        _prepare_shared_runner(
            monkeypatch,
            actual_rows=(128, 61),
            widths=(128, 128),
            graph_mode=state.CUDAGraphMode.FULL,
            for_capture=False,
            padded_reqs=5,
        )


def test_v41_full_decode_twin_keeps_stage_requests_unpadded(monkeypatch):
    runner, _contexts, _replays = _prepare_shared_runner(
        monkeypatch,
        actual_rows=(1, 1),
        widths=(1, 1),
        graph_mode=state.CUDAGraphMode.FULL,
        for_capture=False,
        uniform_token_count=1,
    )

    for index, calls in enumerate(runner.prepare_calls):
        args, _kwargs = calls[0]
        assert args[0].num_reqs_after_padding == 1
        assert args[0].query_start_loc_np.tolist() == [0, 1]
        assert args[2][0].shape == (1, 2)
    # Decode twins keep the eager smla sizing contract.
    assert runner.builder_flags == [[[]], [[]]]
    for stage in range(2):
        assert runner.ubatch_query_start_loc[stage].tolist() == [0, 1, 0, 0, 0]
        assert runner.ubatch_seq_lens[stage].tolist() == [2, 0, 0, 0]


def test_v41_none_warmup_does_not_use_full_graph_materializer(monkeypatch):
    from afd_plugin.model_executor.models.npu import v41_ubatch as runner_module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("NONE warmup must preserve the original eager path")

    monkeypatch.setattr(
        runner_module, "materialize_attention_metadata_by_layer", forbidden
    )
    runner, _contexts, _replays = _prepare_shared_runner(
        monkeypatch,
        actual_rows=(128, 61),
        widths=(128, 128),
        graph_mode=state.CUDAGraphMode.NONE,
        for_capture=True,
    )
    for index, calls in enumerate(runner.prepare_calls):
        args, _kwargs = calls[0]
        assert args[0].num_reqs_after_padding == 1
        assert args[0].query_start_loc_np.tolist() == [0, (128, 61)[index]]
        assert args[2][0].shape == (1, 2)
    for stage in range(2):
        assert runner.ubatch_query_start_loc[stage].tolist() == [
            0,
            (128, 61)[stage],
            0,
            0,
            0,
        ]


def test_engram_model_states_choose_their_real_runner_families(monkeypatch):
    from vllm.v1.worker.gpu import model_runner

    from afd_plugin.compat.patches.npu.mrv2_ubatching import use_npu_ubatch_factory
    from afd_plugin.model_executor.models.npu.v41_microbatch import (
        AFDEngramModelState,
    )
    from afd_plugin.model_executor.models.npu.v41_ubatch import (
        DeepseekV41UBatchRunner,
    )
    from afd_plugin.v1.worker.npu.ubatch_runner import NPUUBatchRunner
    from tests.unit.fakes.vllm_config import npu_v41_dbo_config

    config = npu_v41_dbo_config(attention=2, ffn=4)
    config.parallel_config.use_ubatching = True
    monkeypatch.setattr(
        DeepseekV41UBatchRunner,
        "__new__",
        lambda cls, *args, **kwargs: ("v41", cls),
    )
    monkeypatch.setattr(
        NPUUBatchRunner,
        "__new__",
        lambda cls, *args, **kwargs: ("generic", cls),
    )
    assert not hasattr(AFDEngramModelState, "get_afd_ubatch_runner_cls")
    shared_state = SimpleNamespace(
        get_afd_ubatch_runner_cls=(
            state.AFDDeepseekV41ModelState.get_afd_ubatch_runner_cls
        )
    )

    with use_npu_ubatch_factory(SimpleNamespace(kernel_block_sizes=[128])):
        shared = model_runner.maybe_build_ubatch_runner(
            config, None, shared_state, [], None, 2
        )
        private = model_runner.maybe_build_ubatch_runner(
            config, None, SimpleNamespace(), [], None, 2
        )

    assert shared == ("v41", DeepseekV41UBatchRunner)
    assert private == ("generic", NPUUBatchRunner)


@pytest.mark.parametrize(
    "actual_rows,widths,parent_rows,tiles",
    [
        ((4, 4), (4, 4), 8, False),
        ((2, 0), (4, 4), 8, False),
        ((4, 5), (4, 5), 9, True),
        ((1, 7), (1, 8), 9, True),
        ((1, 126), (1, 126), 127, True),
        ((1, 125), (1, 126), 127, True),
        ((1, 127), (1, 127), 128, True),
        ((1, 126), (1, 128), 129, True),
        ((1, 2046), (1, 2048), 2049, False),
        ((1, 2047), (1, 2047), 2048, True),
        ((1, 2048), (1, 2048), 2049, False),
    ],
)
def test_runner_context_flows_into_compact_replay_without_injected_parent_rows(
    monkeypatch,
    actual_rows,
    widths,
    parent_rows,
    tiles,
):
    from vllm import forward_context
    from vllm.v1.worker import ubatching

    runner, outer_contexts, replays = _prepare_shared_runner(
        monkeypatch,
        actual_rows=actual_rows,
        widths=widths,
    )
    policy = V41NumericPolicy(fused_router=True, fixed_prefill_tiles=True)
    physical_stages = [
        SimpleNamespace(forward_context=context) for context in outer_contexts
    ]
    for index, (outer, replay_state) in enumerate(
        zip(outer_contexts, replays, strict=True)
    ):
        assert outer.additional_kwargs["afd_parent_rows"] == parent_rows
        assert outer.additional_kwargs["afd_valid_rows"] == actual_rows[index]
        assert outer.additional_kwargs["num_tokens"] == widths[index]
        outer.additional_kwargs["afd_metadata"] = object()
        inner = SimpleNamespace(additional_kwargs={}, no_compile_layers={})
        _install_native_replay_context(
            monkeypatch,
            outer=outer,
            inner=inner,
            dbo=True,
            stage=(index, physical_stages),
        )
        replay_state.prepare(
            SimpleNamespace(batch=runner.local_batches[index], pcp_context=None),
            state.CUDAGraphMode.NONE,
        )
        with replay_state.forward_context():
            active = forward_context.get_forward_context()
            assert active is inner
            assert (
                get_afd_parent_rows(
                    active,
                    default_rows=replay_state.num_actual_tokens,
                )
                == parent_rows
            )
            assert active.additional_kwargs["afd_valid_rows"] == (
                replay_state.num_actual_tokens
            )
            assert replay_state.num_actual_tokens <= actual_rows[index]
            assert policy.tiles_short_prefill(
                replay_state.num_actual_tokens,
                get_afd_parent_rows(
                    active,
                    default_rows=replay_state.num_actual_tokens,
                ),
            ) is (tiles and replay_state.num_actual_tokens > 0)
            assert physical_stages[index].forward_context is active
            assert inner.no_compile_layers is outer.no_compile_layers
        assert physical_stages[index].forward_context is outer
        assert outer.additional_kwargs["afd_parent_rows"] == parent_rows
        assert ubatching._CURRENT_CONTEXTS is physical_stages


@pytest.mark.parametrize(
    "actual,padded,tiles",
    [
        (4, 8, False),
        (4, 9, True),
        (127, 127, True),
        (127, 128, True),
        (127, 129, True),
        (2048, 2048, True),
        (2048, 2049, False),
    ],
)
def test_replay_without_dbo_uses_its_prepared_parent_extent(
    replay,
    monkeypatch,
    actual,
    padded,
    tiles,
):
    from vllm import forward_context

    replay.keeps_rows[:] = False
    outer = SimpleNamespace(
        additional_kwargs={"afd_metadata": object()},
        no_compile_layers={},
    )
    inner = SimpleNamespace(additional_kwargs={}, no_compile_layers={})
    _install_native_replay_context(
        monkeypatch,
        outer=outer,
        inner=inner,
        dbo=False,
    )
    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        num_scheduled_tokens=np.array([actual], dtype=np.int32),
        seq_lens_np=np.array([actual], dtype=np.int32),
        query_start_loc_np=np.array([0, actual], dtype=np.int32),
        num_tokens_after_padding=padded,
    )
    replay.prepare(
        SimpleNamespace(batch=batch, pcp_context=None),
        state.CUDAGraphMode.NONE,
    )
    assert "afd_parent_rows" not in outer.additional_kwargs
    with replay.forward_context():
        active = forward_context.get_forward_context()
        parent_rows = get_afd_parent_rows(active, default_rows=actual)
        assert parent_rows == padded
        assert active.additional_kwargs["afd_valid_rows"] == (replay.num_actual_tokens)
        assert replay.num_actual_tokens == min(actual, replay.layers.window)
        policy = V41NumericPolicy(fused_router=True, fixed_prefill_tiles=True)
        assert (
            policy.tiles_short_prefill(replay.num_actual_tokens, parent_rows) is tiles
        )
    assert outer.additional_kwargs == {
        "afd_metadata": outer.additional_kwargs["afd_metadata"]
    }


def test_replay_pcp_tail_inherits_global_parent_extent(replay, monkeypatch):
    from vllm import forward_context

    parent_rows = 129
    replay.parent_starts = np.array([125] * len(replay.keeps_rows))
    local = SimpleNamespace(
        is_dummy=False,
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        seq_lens_np=np.array([parent_rows], dtype=np.int32),
        query_start_loc_np=np.array([0, 3], dtype=np.int32),
        num_tokens_after_padding=3,
    )
    global_batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        seq_lens_np=np.array([parent_rows], dtype=np.int32),
        query_start_loc_np=np.array([0, parent_rows], dtype=np.int32),
        num_tokens_after_padding=parent_rows,
    )
    outer = SimpleNamespace(
        additional_kwargs={"afd_metadata": object()},
        no_compile_layers={},
    )
    inner = SimpleNamespace(additional_kwargs={}, no_compile_layers={})
    _install_native_replay_context(
        monkeypatch,
        outer=outer,
        inner=inner,
        dbo=False,
    )
    replay.prepare(
        SimpleNamespace(
            batch=local,
            pcp_context=SimpleNamespace(global_batch=global_batch),
        ),
        state.CUDAGraphMode.NONE,
    )
    with replay.forward_context():
        active = forward_context.get_forward_context()
        assert get_afd_parent_rows(active, default_rows=3) == parent_rows
        assert active.additional_kwargs["afd_valid_rows"] == 3
    assert replay._input_rows == parent_rows
    assert "afd_parent_rows" not in outer.additional_kwargs


def test_empty_stage_writes_kv_and_hands_off_each_remaining_layer(
    prepared_stages, monkeypatch
):
    from afd_plugin.model_executor.models.npu import v41_ubatch as runner_module

    (first, second), _, actions = prepared_stages
    assert [
        context.additional_kwargs["afd_parent_rows"] for context in (first, second)
    ] == [8, 8]
    assert [
        context.additional_kwargs["afd_valid_rows"] for context in (first, second)
    ] == [2, 2]
    monkeypatch.setattr(
        runner_module, "dbo_maybe_run_recv_hook", lambda: actions.append("receive")
    )
    monkeypatch.setattr(runner_module, "dbo_yield", lambda: actions.append("yield"))
    hidden = torch.ones(2, 4)
    out, mix = first.no_compile_layers["tail"](hidden, hidden, None, None)
    assert actions == ["KV"] + ["receive", "yield"] * 19
    assert not out.any() and not mix.any()
    assert second.no_compile_layers["tail"] == "normal"


def test_pcp_sampling_recovers_global_order_across_both_stages(prepared_stages):
    _, restore, _ = prepared_stages
    rank_major = torch.tensor([0, 3, 4, 7, 1, 2, 5, 6])
    assert rank_major[restore].tolist() == list(range(8))
