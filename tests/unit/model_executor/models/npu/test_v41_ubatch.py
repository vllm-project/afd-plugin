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
            prepare_attn=lambda *_: {},
            decoder_replay_state=SimpleNamespace(empty_tail=empty, layers=layers),
        )
        for empty in (True, False)
    ]
    runner.ubatch_query_start_loc = runner.ubatch_seq_lens = (None, None)
    runner.vllm_config = None
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.stage_attn_groups = ((), ())
    runner.layer_maps = ({"tail": "normal"}, {"tail": "normal"})
    batch = runner.prepare(
        SimpleNamespace(is_dummy=False, num_tokens_after_padding=8),
        (),
        None,
        SimpleNamespace(cg_mode=state.CUDAGraphMode.NONE, uniform_token_count=None),
    )
    return batch.forward_contexts, runner.sampling_restore, actions


def _prepare_shared_runner(
    monkeypatch,
    *,
    actual_rows: tuple[int, int],
    widths: tuple[int, int],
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

    def split(_batch, part, *_args):
        index = next(i for i, candidate in enumerate(parts) if candidate is part)
        width = widths[index]
        actual = actual_rows[index]
        return SimpleNamespace(
            is_dummy=False,
            num_reqs=1,
            idx_mapping_np=np.array([0], dtype=np.int32),
            is_prefilling_np=np.array([True]),
            num_scheduled_tokens=np.array([actual], dtype=np.int32),
            seq_lens_np=np.array([actual_total], dtype=np.int32),
            prefill_len_np=np.array([actual_total], dtype=np.int32),
            query_start_loc_np=np.array([0, actual], dtype=np.int32),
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
    stages = [
        SimpleNamespace(
            pcp_manager=None,
            prepare_attn=lambda *_: {},
            decoder_replay_state=replay_state,
        )
        for replay_state in replays
    ]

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
        model=SimpleNamespace(language_model=SimpleNamespace(model=model)),
    )
    runner.num_ubatches = 2
    runner.stages = stages
    runner.ubatch_query_start_loc = runner.ubatch_seq_lens = (None, None)
    runner.vllm_config = SimpleNamespace(additional_config={})
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.stage_attn_groups = ((), ())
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
    prepared = runner.prepare(
        batch,
        (),
        torch.zeros((1, padded), dtype=torch.int64),
        SimpleNamespace(cg_mode=state.CUDAGraphMode.NONE, uniform_token_count=None),
    )
    return runner, prepared.forward_contexts, replays


@pytest.mark.parametrize("requests", [1, 3, 8])
def test_dspark_single_keeps_request_tables_and_full_token_slots(
    monkeypatch, requests
):  # long-test: drive the complete stage preparation seam
    from afd_plugin.model_executor.models.npu import v41_ubatch as mod

    rows = requests * 5
    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=requests,
        num_reqs_after_padding=requests,
        num_tokens=rows,
        num_tokens_after_padding=rows,
        num_scheduled_tokens=np.full(requests, 5),
        query_start_loc_np=np.arange(requests + 1) * 5,
        seq_lens_np=np.arange(requests) + 128,
        prefill_len_np=np.full(requests, 64),
        is_prefilling_np=np.zeros(requests, dtype=bool),
        is_padding=None,
    )
    monkeypatch.setattr(mod, "get_mrv2_in_profile_run", lambda: False)
    monkeypatch.setattr(
        mod,
        "ubatch_utils",
        SimpleNamespace(
            _slice_input_batch=lambda *args: batch,
            UBatchState=mod.ubatch_utils.UBatchState,
        ),
    )
    monkeypatch.setattr(mod, "build_attn_state", lambda *_: None)
    monkeypatch.setattr(mod, "build_slot_mappings_by_layer", lambda *_: {})
    runner = object.__new__(mod.DeepseekV41UBatchRunner)
    runner.model_state = SimpleNamespace(pcp_manager=None, decoder_replay_state=None)
    runner.vllm_config = SimpleNamespace(speculative_config=object())
    runner.kv_cache_config = None
    runner.stages = [SimpleNamespace(decoder_replay_state=None)] * 2
    runner._single_decode = True
    runner._verify_width = 5
    runner._decode_stages = [mod.V41PDDecodeStage(i, 5) for i in range(2)]
    runner.ubatch_query_start_loc = runner.ubatch_seq_lens = (None, None)
    runner.stage_attn_groups = ((), ())
    runner.layer_maps = ({}, {})
    ctx = SimpleNamespace(additional_kwargs={}, no_compile_layers={})
    runner._make_forward_contexts = lambda *_: [ctx]

    def prepare(child, mode, tables, slots, *args, ubatch_idx):
        assert ubatch_idx == 0 and child.max_query_len == 5
        assert tables[0].tolist() == list(range(requests))
        assert slots.tolist() == [list(range(rows))]
        return {}

    runner._prepare_decode_child = prepare
    prepared = runner.prepare(
        batch,
        (torch.arange(16),),
        torch.arange(64)[None, :],
        SimpleNamespace(cg_mode=state.CUDAGraphMode.NONE, uniform_token_count=None),
    )
    (part,) = prepared.slices
    assert part.request_slice == slice(0, requests)
    assert part.token_slice == slice(0, rows)
    assert ctx.additional_kwargs["afd_valid_rows"] == rows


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
