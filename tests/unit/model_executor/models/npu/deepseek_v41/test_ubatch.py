# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""V4.1 stage layout and Mega handoffs on CPU, with native runtime seams stubbed."""

import sys
from collections import namedtuple
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from tests.unit.fakes.async_ffn import load_host_module

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
from tests.unit.fakes.deepseek_v41 import CpuGpuBuffer, ReplayState  # noqa: E402


@dataclass
class Slice:
    request_slice: slice
    token_slice: slice

    @property
    def num_tokens(self):
        return self.token_slice.stop - self.token_slice.start


@pytest.fixture
def runtime(monkeypatch):
    def stub(name, **attrs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    current = SimpleNamespace(ubatch_idx=0)

    cached = torch.full((10,), -1)

    def slice_batch(batch, part, *_):
        positions = batch.positions[part.token_slice]
        lens = np.array([len(positions)])
        return SimpleNamespace(
            positions=positions,
            input_ids=positions,
            num_reqs=1,
            num_tokens=len(positions),
            num_tokens_after_padding=len(positions),
            is_padding=False,
            num_scheduled_tokens=lens,
            seq_lens_np=lens,
            prefill_len_np=lens,
        )

    class HostRunner:
        def _make_forward_contexts(self, parts, metadata, mappings, padding):
            return [
                SimpleNamespace(
                    attn_metadata=m, additional_kwargs={}, no_compile_layers={}
                )
                for m in metadata
            ]

        def begin_capturable_run(self, forward, inputs, state, for_capture):
            outputs = []
            for i in range(len(state.slices)):
                current.ubatch_idx = i
                outputs.append(forward(**inputs))
            return outputs

    utils = SimpleNamespace(
        create_ubatch_slices=lambda batch, count: batch.parts,
        _slice_input_batch=slice_batch,
        UBatchState=namedtuple("UBatchState", ["slices", "contexts"]),
    )
    stub("vllm.forward_context", get_forward_context=lambda: current)
    stub(
        "vllm_ascend.models.deepseek_v41.decoder_replay_state",
        DecoderReplayInputs=SimpleNamespace,
    )
    stub("vllm.v1.utils", CpuGpuBuffer=CpuGpuBuffer)
    stub("vllm.v1.worker.gpu", ubatch_utils=utils)
    stub(
        "vllm.v1.worker.gpu.attn_utils",
        build_slot_mappings_by_layer=lambda slots, config: slots,
    )
    stub("vllm.v1.worker.ubatch_utils", UBatchSlice=Slice)
    stub(
        "vllm_ascend.ops.rope_dsv4",
        get_cos_and_sin_dsa=lambda positions, *, use_cache: (
            (positions.clone(), -positions) if not use_cache else (cached, cached)
        ),
    )
    stub(
        "vllm_ascend.worker.v2.attn_utils",
        build_attn_state=lambda *args: None,
        initialize_kernel_block_table_buffers=None,
    )
    stub("vllm_ascend.worker.v2.pcp_manager", AscendPCPManager=object)
    stub("vllm_ascend.worker.v2.utils", prepare_v41_source_rope=lambda groups: None)
    stub(
        "afd_plugin.compat.patches.npu.mrv2_ubatching",
        use_npu_input_batch_slicing=nullcontext,
    )
    stub("afd_plugin.v1.worker.npu.ubatch_runner", NPUUBatchRunner=HostRunner)
    module = load_host_module(
        monkeypatch, "afd_plugin.model_executor.models.npu.deepseek_v41.ubatch"
    )
    runner = module.DeepseekV41UBatchRunner()
    runner.device = "cpu"
    runner.num_ubatches = 2
    runner.ubatch_query_start_loc = runner.ubatch_seq_lens = [None, None]
    runner.attn_groups = []
    runner.stage_attn_groups = [[], []]
    runner.kv_cache_config = None
    runner.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2)
    )

    def prepare_attn(batch, *_, for_capture=False):
        rows = cached[: len(batch.positions)]
        rows.copy_(batch.positions)
        return {"layer": SimpleNamespace(cos=rows, sin=rows, num_prefills=0)}

    buf = SimpleNamespace(gpu=cached)
    runner.model_state = SimpleNamespace(
        pcp_manager=None,
        decoder_replay_state=None,
        _replay_start=buf,
        _global_replay_start=buf,
        prepare_attn=prepare_attn,
    )
    return module, runner


@pytest.fixture
def pcp_run(runtime):
    _, runner = runtime
    parent = runner.model_state
    batch = SimpleNamespace(
        is_dummy=False,
        positions=torch.arange(10),
        parts=[Slice(slice(0, 1), slice(0, 4)), Slice(slice(1, 2), slice(4, 10))],
    )
    parent.pcp_manager = SimpleNamespace(
        global_batch=batch, build_attention_context=lambda *args: None
    )
    parent.has_pending_engram = True
    parent._engram_inputs = {}

    def prepare_engram():
        rows = batch.positions[parent._engram_inputs["token_indices"]]
        return {
            "engram_lookups": {"layer": rows, "packed": (rows, rows + 10)},
            "engram_mask": torch.ones(
                parent._engram_inputs["padded_tokens"], dtype=torch.bool
            ),
        }

    parent.prepare_engram = prepare_engram
    runner.stages = []
    # Native per-stage layout on rank 0: first/last token of stage 0;
    # first and last two tokens of stage 1. Rank 1 owns the intervening tokens.
    for gather, restore in (([0, 3], [0, 2, 3, 1]), ([0, 4, 5], [0, 3, 4, 5, 1, 2])):

        def partition(b, desc, ids=gather):
            b.positions = b.positions[ids]
            b.input_ids = b.input_ids[ids]
            b.num_tokens = b.num_tokens_after_padding = len(ids)
            return b

        pcp = SimpleNamespace(
            _local_gather_idx=torch.tensor(gather),
            _hidden_restore_idx=torch.tensor(restore),
            partition_batch=partition,
            prepare_attn=lambda b: ((), None),
        )
        runner.stages.append(
            SimpleNamespace(
                pcp_manager=pcp,
                decoder_replay_state=None,
                prepare_attn=parent.prepare_attn,
            )
        )
    runner.layer_maps = [{}, {}]
    state = runner.prepare(batch, (), None, SimpleNamespace(cg_mode=None))
    lookups = runner.begin_capturable_run(
        lambda engram_lookups, **kwargs: engram_lookups, {}, state
    )
    return parent.pcp_manager, lookups


def test_sampling_restores_rank_major_outputs_to_global_token_order(pcp_run):
    manager, _ = pcp_run
    gathered = torch.tensor([0, 3, 4, 8, 9, 1, 2, 5, 6, 7])
    assert gathered[manager._hidden_restore_idx].tolist() == list(range(10))


def test_engram_lookups_use_parent_token_offsets_for_each_stage(pcp_run):
    _, lookups = pcp_run
    assert [item["layer"].tolist() for item in lookups] == [[0, 3], [4, 8, 9]]
    for item in lookups:
        torch.testing.assert_close(item["packed"], (item["layer"], item["layer"] + 10))


@pytest.fixture
def staged_replay(runtime):
    _, runner = runtime
    rows = torch.tensor([11])
    shared = SimpleNamespace(rows=rows, flashmla_prefill_plans={"parent": 1})
    messages = []

    def layer(index):
        def handoff(hidden, input_ids):
            messages.append(
                (index, hidden.shape, None if input_ids is None else input_ids.shape)
            )

        attn = SimpleNamespace(v41_layer_name=f"attn{index}", shared_state=shared)
        return SimpleNamespace(mlp=handoff, self_attn=attn)

    layers = SimpleNamespace(
        row_buffers=[rows], write_batch_kv=lambda *args: messages.append(("kv", *args))
    )
    model = SimpleNamespace(
        shared_attention_state=shared,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=2)
        ),
        decoder_replay_start=1,
        end_layer=3,
        layers=[layer(i) for i in range(3)],
        decoder_replay_layers=layers,
    )
    parent = runner.model_state
    parent.model = SimpleNamespace(model=model)
    parent.decoder_replay_state = ReplayState(runner.vllm_config, layers, runner.device)
    runner._init_stages()
    return runner, shared, messages


@pytest.mark.parametrize("has_ids", [False, True])
@pytest.mark.parametrize("pcp", [1, 2])
def test_empty_replay_writes_kv_then_hands_off_zero_rows_per_layer(
    staged_replay, has_ids, pcp, monkeypatch
):
    runner, _, messages = staged_replay
    cfg = runner.model_state.model.model.vllm_config.parallel_config
    cfg.prefill_context_parallel_size = pcp
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.ubatching",
        SimpleNamespace(dbo_yield=lambda: messages.append("yield")),
    )
    hidden, pre_mix = torch.ones(3, 2, 4), torch.ones(3, 2)
    positions = torch.arange(3)
    ids = positions if has_ids else None
    layers = runner.stages[0].decoder_replay_state.layers
    layers.skip_decoder = True
    layers.write_batch_kv(hidden, pre_mix, positions, ids)
    id_shape = (0,) if has_ids else None
    kv, *handoffs = messages
    assert kv[0] == "kv"
    torch.testing.assert_close(kv[1:], (hidden, pre_mix, positions, ids))
    if pcp == 1:
        assert handoffs == ["yield", "yield"]
    else:
        assert handoffs == [(1, (0, 4), id_shape), (2, (0, 4), id_shape)]


def test_stage_one_replay_and_attention_share_only_their_own_rows(staged_replay):
    runner, shared, _ = staged_replay
    _, stage1 = runner.layer_maps
    first, second = (stage.decoder_replay_state for stage in runner.stages)
    runner.model_state.decoder_replay_state.keeps_rows[0] = True
    assert first.keeps_rows[0] and second.keeps_rows[0]
    stage1["attn0"].shared_state.rows.fill_(22)
    stage1["attn0"].shared_state.flashmla_prefill_plans.clear()
    assert shared.flashmla_prefill_plans == {"parent": 1}
    assert second.layers.row_buffers[0].item() == 22
    assert first.layers.row_buffers[0].item() == shared.rows.item() == 11


def test_ubatches_without_pending_engram_do_not_require_lookups(runtime):
    _, runner = runtime

    def prepare_engram():
        assert runner.model_state.has_pending_engram, "no pending lookup"

    runner.model_state.has_pending_engram = False
    runner.model_state.prepare_engram = prepare_engram
    runner.engram_indices = []
    positions = torch.arange(2)
    slices = [Slice(slice(i, i + 1), slice(i, i + 1)) for i in range(2)]
    state = SimpleNamespace(slices=slices)
    outputs = runner.begin_capturable_run(
        lambda positions: positions, {"positions": positions}, state
    )
    assert len(outputs) == 2
    for result in outputs:
        torch.testing.assert_close(result, positions)


def test_pcp1_decode_preserves_rope_positions_across_stages(runtime):
    _, runner = runtime
    runner.stages = [runner.model_state, runner.model_state]
    runner.layer_maps = [{}, {}]
    positions = torch.tensor([17, 31])
    batch = SimpleNamespace(
        is_dummy=False,
        positions=positions,
        parts=[Slice(slice(i, i + 1), slice(i, i + 1)) for i in range(2)],
    )
    state = runner.prepare(batch, (), positions[None, :], SimpleNamespace(cg_mode=None))
    for ctx, expected in zip(
        state.contexts, (positions[:1], positions[1:]), strict=True
    ):
        entry = ctx.attn_metadata["layer"]
        assert torch.equal(entry.cos, expected)
        assert torch.equal(entry.sin, -expected)
