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

from afd_plugin.model_executor.models.npu import v41_state as state  # noqa: E402


@pytest.fixture
def replay():
    class HostReplay(state.AFDDeepseekV41ReplayState):
        # Stop at the boundary where Ascend would launch the gather kernel.
        def _prepare_compact_replay(self, inputs, plan):
            self.layers.num_padded_rows = plan.num_tokens

    value = object.__new__(HostReplay)
    value.layers = SimpleNamespace(window=4)
    value.slots = ()
    value.keeps_rows = np.array([False, True, False, False, False])
    return value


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
    parent = SimpleNamespace(global_batch=None, build_attention_context=lambda *_: None)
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
        SimpleNamespace(is_dummy=False),
        (),
        None,
        SimpleNamespace(cg_mode=state.CUDAGraphMode.NONE),
    )
    return batch.forward_contexts, runner.sampling_restore, actions


def test_empty_stage_writes_kv_and_hands_off_each_remaining_layer(
    prepared_stages, monkeypatch
):
    from afd_plugin.model_executor.models.npu import v41_ubatch as runner_module

    (first, second), _, actions = prepared_stages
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
