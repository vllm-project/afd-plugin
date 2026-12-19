# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Real graph reads of stage-owned inputs, independent of checkpoint attention.

The builders below expose the upstream mutable storage contract. NPU kernels
read the pointers captured from the actual adapter before and after live input
updates; full MLA/DSA operators and A/F transport belong to the model E2Es.
"""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
pytest.importorskip("vllm_ascend")

import vllm_ascend.ops  # noqa: E402, F401
from vllm.config import CUDAGraphMode  # noqa: E402

# Match the real worker's import order before Ascend attn_utils resolves the
# native speculator module through its parent package.
from vllm.v1.worker.gpu import model_runner  # noqa: E402, F401
from vllm_ascend.attention.dsa_v1 import AscendDSAMetadata  # noqa: E402
from vllm_ascend.attention.mla_v1 import AscendMLAMetadata  # noqa: E402
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata  # noqa: E402
from vllm_ascend.ops import rope_dsv4  # noqa: E402
from vllm_ascend.ops.rope_dsv4 import RopeDataProxy  # noqa: E402

from afd_plugin.v1.worker.npu import (  # noqa: E402
    attention_metadata,
    ubatch_runner,
)


@pytest.mark.parametrize("backend", ["mla", "sfa", "dsa"])
def test_full_graph_reads_updated_block_ids_and_stage_rope(monkeypatch, backend):
    if not torch.npu.is_available():
        pytest.skip("requires an allocated NPU")
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    runner = object.__new__(ubatch_runner.NPUUBatchRunner)
    runner.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8)
    )
    runner.parallel_config = object()
    runner.model_state = SimpleNamespace(max_model_len=128)
    runner.stage_attn_groups = [0, 1]
    runner._uses_mla_graph_params = backend == "mla"
    runner._stage_block_tables = [None, None]
    runner._stage_rope_buffers = [{}, {}]
    runner.ubatch_seq_lens = [torch.empty(4), torch.empty(4)]
    shared_cos = torch.empty(2, 1, device=device)
    shared_sin = torch.empty_like(shared_cos)
    built_tables = []
    if backend == "dsa":
        state = rope_dsv4.RopeGlobalState()
        state.layer_info["layer"] = ("stage-rope", ["default"])
        monkeypatch.setattr(rope_dsv4, "_ROPE_STATE", state)

    def dsa_rope(cos, sin):
        data = {"stage-rope": {"default": (cos, sin)}}
        return RopeDataProxy(data), RopeDataProxy(data, is_cos=False)

    def build(**kwargs):
        table = kwargs["block_tables"][0]
        built_tables.append(table)
        if backend != "mla":
            table[kwargs["num_actual_reqs"] :].zero_()
        shared_cos.copy_(kwargs["positions"].float().view(2, 1) * 3)
        shared_sin.copy_(kwargs["positions"].float().view(2, 1) * 5)
        if backend == "mla":
            metadata = object.__new__(AscendMLAMetadata)
            metadata.prefill = None
            metadata.decode = SimpleNamespace(cos=shared_cos, sin=shared_sin)
        elif backend == "sfa":
            metadata = object.__new__(AscendSFAMetadata)
            metadata.cos, metadata.sin = shared_cos, shared_sin
        else:
            metadata = object.__new__(AscendDSAMetadata)
            cos, sin = dsa_rope(shared_cos, shared_sin)
            metadata.req_metadata = SimpleNamespace(cos=cos, sin=sin)
        return {"layer": metadata}

    monkeypatch.setattr(ubatch_runner, "build_attn_metadata", build)
    monkeypatch.setattr(
        attention_metadata,
        "get_cos_and_sin_dsa",
        lambda positions, use_cache: dsa_rope(
            positions.float().view(2, 1) * 3,
            positions.float().view(2, 1) * 5,
        ),
    )
    positions = [
        torch.tensor([1, 2], device=device),
        torch.tensor([6, 7], device=device),
    ]
    tables = [
        torch.tensor([[3, 4], [9, 10]], dtype=torch.int32, device=device),
        torch.tensor([[17, 18], [25, 26]], dtype=torch.int32, device=device),
    ]

    def prepare(stage, capturing):
        batch = SimpleNamespace(
            num_tokens=1,
            num_tokens_after_padding=2,
            num_reqs=1,
            num_reqs_after_padding=2,
            query_start_loc=torch.tensor([0, 1, 1], device=device),
            query_start_loc_np=np.array([0, 1, 1], dtype=np.int32),
            num_scheduled_tokens=np.array([1], dtype=np.int32),
            seq_lens=torch.tensor([1, 0], device=device),
            seq_lens_np=np.array([1, 0], dtype=np.int32),
            seq_lens_cpu_upper_bound=torch.tensor([1, 0]),
            positions=positions[stage],
            attn_state=object(),
            is_prefilling_np=np.array([False, False]),
        )
        return runner._prepare_attn(
            batch,
            CUDAGraphMode.FULL,
            (tables[stage],),
            torch.full((1, 2), -1, device=device),
            [],
            None,
            for_capture=capturing,
            ubatch_idx=stage,
        )["layer"]

    def rope(metadata):
        if backend == "mla":
            return metadata.decode.cos, metadata.decode.sin
        if backend == "sfa":
            return metadata.cos, metadata.sin
        assert isinstance(metadata.req_metadata.cos, RopeDataProxy)
        assert isinstance(metadata.req_metadata.sin, RopeDataProxy)
        return metadata.req_metadata.cos["layer"], metadata.req_metadata.sin["layer"]

    captured = [prepare(stage, True) for stage in range(2)]
    captured_tables = list(built_tables)
    addresses = [
        (table.data_ptr(), *(value.data_ptr() for value in rope(metadata)))
        for table, metadata in zip(captured_tables, captured, strict=True)
    ]
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = [
            table[:, :1].float() + sum(rope(metadata))
            for table, metadata in zip(captured_tables, captured, strict=True)
        ]

    for stage in range(2):
        tables[stage].add_(100)
        positions[stage].add_(7)
    live = [prepare(stage, False) for stage in range(2)]
    assert [
        (table.data_ptr(), *(value.data_ptr() for value in rope(metadata)))
        for table, metadata in zip(built_tables[2:], live, strict=True)
    ] == addresses
    assert addresses[0][1] != addresses[1][1]
    graph.replay()
    for stage, output in enumerate(outputs):
        expected_table = tables[stage].clone()
        if backend != "mla":
            expected_table[1:].zero_()
            assert tables[stage][1, 0].item() != 0
        torch.testing.assert_close(
            output.cpu(),
            (expected_table[:, :1].float() + positions[stage].view(2, 1) * 8).cpu(),
        )
    graph.reset()


@pytest.fixture
def v41_decode_child(monkeypatch):
    if not torch.npu.is_available():
        pytest.skip("requires an allocated NPU")
    from vllm_ascend.attention.dsa_v41 import (
        AscendDSAV41Metadata,
        AscendDSAV41MetadataBuilder,
    )

    from afd_plugin.model_executor.models.npu.v41_decode_graph import V41DecodeStage

    monkeypatch.setitem(rope_dsv4._ROPE_STATE.layer_info, "rope", ("cfg", ["swa"]))
    torch.npu.set_device(0)
    device = torch.device("npu:0")

    def child(index):
        stage = V41DecodeStage(index)
        builder = object.__new__(AscendDSAV41MetadataBuilder)
        builder._uses_a5_packed_cache = True
        builder._device_metadata_enabled = False
        batch = SimpleNamespace(
            num_reqs=1,
            num_tokens=1,
            is_dummy=False,
            is_prefilling_np=np.array([False]),
            num_scheduled_tokens=np.array([1]),
            seq_lens_np=np.array([126], dtype=np.int32),
            query_start_loc_np=np.array([0, 1], dtype=np.int32),
            positions=torch.zeros(1, device=device, dtype=torch.int32),
            seq_lens=torch.zeros(1, device=device, dtype=torch.int32),
            query_start_loc=torch.arange(2, device=device, dtype=torch.int32),
        )
        slots = torch.zeros_like(batch.positions)
        table = torch.zeros_like(slots)
        buffer = torch.empty_like(table)
        cache = SimpleNamespace(kv_cache=torch.zeros_like(slots))
        ctx = SimpleNamespace(ubatch_idx=index, no_compile_layers={"source": cache})

        def build(step_slots):
            rope = {"cfg": {"swa": (batch.positions.clone(), batch.positions + 1)}}
            return {
                "layer": AscendDSAV41Metadata(
                    block_table=buffer.copy_(table),
                    query_start_loc=batch.query_start_loc,
                    seq_lens=batch.seq_lens.clone(),
                    slot_mapping=step_slots.clone(),
                    positions=batch.positions.clone(),
                    cos=RopeDataProxy(rope),
                    sin=RopeDataProxy(rope, is_cos=False),
                    compress_ratio=2,
                    storage_block_size=128,
                    is_compressor_state=False,
                    cache_kind="index_k",
                    num_actual_tokens=1,
                    num_input_tokens=1,
                    num_reqs=1,
                    num_actual_reqs=1,
                    num_decodes=1,
                    max_query_len=1,
                )
            }

        def prefix(h, mix, ids):
            m = ctx.attn_metadata["layer"]
            return (
                h
                + mix
                + ids
                + m.seq_lens
                + m.positions
                + m.slot_mapping
                + m.block_table
                + m.cos["rope"]
                + m.sin["rope"]
                + attn.shared_state.topk_lengths
                + ctx.no_compile_layers["source"].kv_cache,
            )

        impl = SimpleNamespace(
            multistream_dsv4_dsa_overlap=False,
            role=SimpleNamespace(
                has_long_context=True,
                is_kv_source=False,
                is_index_source=False,
                compress_ratio=2,
            ),
            long_kv_source_prefix="source",
            _get_layer_metadata=lambda md: SimpleNamespace(
                swa=md["layer"], indexer=None
            ),
        )
        attn = SimpleNamespace(
            v41_impl=impl,
            rotary_emb=SimpleNamespace(layername="rope"),
            shared_state=SimpleNamespace(
                topk_indices=torch.zeros_like(slots),
                topk_lengths=torch.zeros_like(slots),
                candidates=torch.zeros_like(slots),
                candidate_lengths=torch.zeros_like(slots),
            ),
            kv_transfer_cache_names=(),
            dsa_attn=SimpleNamespace(
                swa_cache_layer=SimpleNamespace(kv_cache=torch.zeros_like(slots))
            ),
        )
        layer = SimpleNamespace(
            layer_idx=0, self_attn=attn, mlp=object(), decode_prefix=prefix
        )

        def prepare(step_slots):
            return stage.prepare(
                batch,
                (table,),
                step_slots,
                (buffer,),
                (builder,),
                lambda: build(step_slots),
            )

        def run(n):
            batch.seq_lens_np[0] = n
            batch.seq_lens.fill_(n)
            batch.positions.fill_(n - 1)
            slots.fill_(n + index)
            table.fill_(n // 128 + index)
            cache.kv_cache.fill_(n)
            attn.shared_state.topk_lengths.fill_(n // 2)
            ctx.attn_metadata = prepare(slots.clone() if n == 125 else slots)
            args = (layer, ctx, slots + 1, table + 2, slots + 3)
            output = stage.prefix(*args)
            if n in (125, 126):
                assert output is None  # eager warmup
                return None
            assert output is not None
            m = ctx.attn_metadata["layer"]
            assert m.max_cache_seq_len == n // 2
            assert m.seq_lens_cpu.tolist() == [n]
            if n == 129:
                lengths = attn.shared_state.topk_lengths
                attn.shared_state.topk_lengths = lengths.clone()
                assert stage.prefix(*args) is None
                attn.shared_state.topk_lengths = lengths
                source = cache.kv_cache
                cache.kv_cache = source.clone()
                assert stage.prefix(*args) is None
                cache.kv_cache = source
                if index == 0:
                    old_cos, old_sin = m.cos._data["cfg"]["swa"]
                    m.cos._data["cfg"]["swa"] = (old_cos.clone(), old_sin)
                    batch.positions.fill_(129)
                    ctx.attn_metadata = prepare(slots)
                    fresh = ctx.attn_metadata["layer"]
                    assert stage.prefix(*args) is None
                    assert (old_cos.item(), old_sin.item()) == (128, 129)
                    assert fresh.cos["rope"].item() == 129
                    assert fresh.sin["rope"].item() == 130
                ctx.attn_metadata = prepare(slots.clone())
                assert (
                    ctx.attn_metadata["layer"].slot_mapping.data_ptr()
                    != m.slot_mapping.data_ptr()
                )
            return output[0]

        return run

    return child


def test_v41_decode_graphs_keep_live_child_inputs(v41_decode_child):
    children = [v41_decode_child(0), v41_decode_child(1)]
    addresses: list[int] = []
    for n in (125, 126, 127, 128, 129):
        outputs = [run(n) for run in children]
        if n in (125, 126):
            continue
        for i, value in enumerate(outputs):
            expected = 3 * (n + i) + 2 * (n // 128 + i) + 2 * n + 5
            assert value.item() == expected + n + n // 2 + (n - 1) + n
        current = [v.data_ptr() for v in outputs]
        assert current[0] != current[1]
        if addresses:
            assert current == addresses
        addresses = current
