# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-side admission tests for the two one-token decode graphs."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.model_executor.models.npu.v41_decode_graph import (  # noqa: E402
    V41DecodeStage,
    is_decode_pair,
)


@pytest.mark.parametrize(
    "overrides,eligible",
    [
        ({}, True),
        ({"seq_lens_np": [127, 129]}, True),
        ({"is_dummy": True}, False),
        ({"num_reqs": 1}, False),
        ({"num_reqs_after_padding": 4}, False),
        ({"num_tokens_after_padding": 4}, False),
        ({"num_tokens": 3}, False),
        ({"num_scheduled_tokens": [2, 0]}, False),
        ({"is_prefilling_np": [False, True]}, False),
        ({"seq_lens_np": [128, 1]}, False),
    ],
)
def test_only_unpadded_decode_pair_is_eligible(overrides, eligible):
    batch = dict(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=2,
        num_tokens_after_padding=2,
        is_dummy=False,
        num_scheduled_tokens=[1, 1],
        is_prefilling_np=[False, False],
        seq_lens_np=[2, 128],
    )
    assert is_decode_pair(SimpleNamespace(**(batch | overrides))) == eligible


@pytest.fixture
def decoder(monkeypatch):
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from afd_plugin.model_executor.models.npu import deepseek_v41 as model

    class Attention:
        def __init__(self):
            self.v41_impl = SimpleNamespace(forward=self.forward)

        def forward(self, attn, pos, x, out):
            return out.copy_(2 * x)

        def __call__(self, pos, x, scale):
            return 2 * x

    class Experts:
        def __init__(self):
            self.requests = []

        def route(self, x, ids):
            return x * 3, x + 1, ids

        def run_experts(self, x, logits, weights, ids):
            self.requests.append((x, logits, weights, ids))
            return x + logits * weights + ids

        def __call__(self, x, input_ids, already_sequence_parallel):
            return self.run_experts(x, *self.route(x, input_ids))

    class Decoder(model.AFDDeepseekV41DecoderLayer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.use_sequence_parallel = False
            self._use_decode_graphs = True
            self.self_attn = Attention()
            self.mlp = Experts()
            self.input_layernorm = self.post_attention_layernorm = torch.nn.Identity()
            self.hc_attn_fn = self.hc_attn_scale = self.hc_attn_base = 1
            self.hc_ffn_fn = self.hc_ffn_scale = self.hc_ffn_base = 2

        def hc_pre(self, x, fn, scale, base, mix):
            return x + mix, mix + scale, mix - base, mix * fn

        def hc_post(self, x, residual, post, comb):
            return x * post + residual * comb

    ctx = SimpleNamespace(additional_kwargs={})
    monkeypatch.setattr(model, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(model, "dbo_current_ubatch_id", lambda: 0)
    return Decoder(), ctx


def test_prefix_preserves_native_router_handoff_and_delayed_mix(decoder):
    layer, ctx = decoder
    args = dict(
        positions=torch.tensor([42]),
        hidden_states=torch.tensor([3.0]),
        pre_mix=torch.tensor([2.0]),
        input_ids=torch.tensor([7]),
    )
    expected = layer(**args)
    ctx.additional_kwargs["afd_v41_decode_stage"] = SimpleNamespace(
        index=0, prefix=lambda layer, ctx, *inputs: layer.decode_prefix(*inputs)
    )
    torch.testing.assert_close(layer(**args), expected)
    eager, captured = layer.mlp.requests
    torch.testing.assert_close(captured, eager)


def test_prefix_error_never_retries_attention_or_sends_cam(decoder):
    layer, ctx = decoder

    def failed_prefix(*args):
        raise RuntimeError("after KV write")

    ctx.additional_kwargs["afd_v41_decode_stage"] = SimpleNamespace(
        index=0, prefix=failed_prefix
    )
    with pytest.raises(RuntimeError, match="after KV write"):
        layer(
            torch.tensor([42]),
            torch.tensor([3.0]),
            torch.tensor([2.0]),
            input_ids=torch.tensor([7]),
        )
    assert not layer.mlp.requests


@pytest.fixture
def child(monkeypatch, decoder):
    """Use real DSA metadata with a host-only submission boundary."""
    import numpy as np
    from vllm_ascend.attention.dsa_v41 import (
        AscendDSAV41Metadata,
        AscendDSAV41MetadataBuilder,
    )

    layer, ctx = decoder
    layer.layer_idx = 3
    attn = layer.self_attn
    attn.rotary_emb = SimpleNamespace(layername="rope")
    attn.shared_state = SimpleNamespace(
        topk_indices=torch.ones(1),
        topk_lengths=torch.ones(1),
        candidates=torch.ones(1),
        candidate_lengths=torch.ones(1),
    )
    attn.dsa_attn = SimpleNamespace(
        swa_cache_layer=SimpleNamespace(kv_cache=torch.zeros(1))
    )
    attn.kv_transfer_cache_names = ()
    attn.indexer = SimpleNamespace(packed_cache_ops=object())
    impl = attn.v41_impl
    impl.multistream_dsv4_dsa_overlap = False
    impl.long_kv_source_prefix = "other.long"
    impl.index_k_source_prefix = "other.index"
    impl.role = SimpleNamespace(
        has_long_context=True,
        compress_ratio=2,
        is_index_source=True,
        is_kv_source=False,
        uses_candidate_filter=True,
    )
    impl._get_layer_metadata = lambda md: SimpleNamespace(
        swa=md["layer"], indexer=SimpleNamespace(cache=md["layer"])
    )
    ctx.no_compile_layers = {
        "other.long": SimpleNamespace(kv_cache=torch.zeros(1)),
        "other.index": SimpleNamespace(kv_cache=(torch.ones(1), torch.ones(1))),
        "other.index_folded": SimpleNamespace(kv_cache=torch.ones(1)),
    }
    ctx.ubatch_idx = 0
    stage = V41DecodeStage(0)
    builder = object.__new__(AscendDSAV41MetadataBuilder)
    builder._uses_a5_packed_cache = True
    builder._device_metadata_enabled = False
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=1,
        is_dummy=False,
        is_prefilling_np=np.array([False]),
        num_scheduled_tokens=[1],
        seq_lens_np=np.array([127]),
        query_start_loc_np=np.array([0, 1]),
        positions=torch.tensor([126]),
        seq_lens=torch.tensor([127]),
        query_start_loc=torch.arange(2),
    )
    slots, table = torch.tensor([126]), torch.tensor([0])

    def build():
        return {
            "layer": AscendDSAV41Metadata(
                block_table=table,
                query_start_loc=batch.query_start_loc,
                seq_lens=batch.seq_lens,
                positions=batch.positions,
                slot_mapping=slots,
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
                cos={"rope": torch.ones(1)},
                sin={"rope": torch.zeros(1)},
                a5_smla_plans={2: torch.ones(1)},
            )
        }

    def prepare(owner=stage):
        ctx.attn_metadata = owner.prepare(
            batch, (table,), slots, (table,), (builder,), build
        )
        return ctx.attn_metadata["layer"]

    events: list[str] = []

    class Graph:
        def replay(self):
            events.append("submit")

    runtime = SimpleNamespace(
        NPUGraph=Graph,
        graph=lambda *a, **kw: nullcontext(),
        Stream=object,
        current_stream=lambda: 1,
    )
    monkeypatch.setattr(torch, "npu", runtime, raising=False)
    prepare()
    plane = prepare()
    ctx.additional_kwargs["afd_v41_decode_stage"] = stage
    inputs = (torch.tensor([3.0]), torch.tensor([2.0]), torch.tensor([7]))
    return SimpleNamespace(
        stage=stage,
        ctx=ctx,
        layer=layer,
        batch=batch,
        plane=plane,
        prepare=prepare,
        prefix=lambda owner=stage: owner.prefix(layer, ctx, *inputs),
        runtime=runtime,
        events=events,
        forward=lambda: layer(batch.positions, *inputs[:2], input_ids=inputs[2]),
    )


@pytest.mark.parametrize(
    "target",
    [
        "topk_indices",
        "topk_lengths",
        "candidates",
        "candidate_lengths",
        "other.long",
        "other.index",
        "other.index_folded",
        "stream",
        "rope",
    ],
)
def test_prefix_rejects_rebound_sources_before_submission(child, target):
    assert child.prefix() is not None
    if target == "stream":
        child.runtime.current_stream = lambda: 2
    elif target == "rope":
        child.plane.cos["rope"] = child.plane.cos["rope"].clone()
    elif target.startswith("other."):
        cache = child.ctx.no_compile_layers[target]
        if target == "other.index":
            k, scale = cache.kv_cache
            cache.kv_cache = k, scale.clone()
        else:
            cache.kv_cache = cache.kv_cache.clone()
    else:
        shared = child.layer.self_attn.shared_state
        setattr(shared, target, getattr(shared, target).clone())
    child.events.clear()
    assert child.prefix() is None
    assert child.events == []


@pytest.mark.parametrize("field", ["positions", "slot_mapping", "block_table", "plan"])
def test_rebound_metadata_falls_back_before_replay(child, field):
    if field == "plan":
        child.plane.a5_smla_plans[2] = torch.zeros(1)
    else:
        setattr(child.plane, field, getattr(child.plane, field).clone())
    child.events.clear()
    assert child.prepare() is not child.plane
    assert child.prefix() is None
    assert child.events == []


@pytest.mark.parametrize("change", ["stream", "c1", "executor", "slot_stride"])
def test_unsupported_child_keeps_eager_metadata(child, change):
    if change == "stream":
        child.runtime.current_stream = lambda: 2
    elif change == "c1":
        child.plane.compress_ratio = 1
    elif change == "executor":
        child.plane.device_metadata_executor = object()
    else:
        child.plane.slot_mapping = child.plane.slot_mapping.as_strided((1,), (2,))
    child.events.clear()
    assert child.prepare() is not child.plane
    assert child.prefix() is None
    assert not child.events


def test_live_decode_survives_interleaved_eager_step(child):
    for n in (127, 128, 129):
        child.batch.seq_lens_np[0] = n
        child.batch.seq_lens.fill_(n)
        child.batch.positions.fill_(n - 1)
        child.plane.block_table.fill_(n // 128)
        child.batch.is_prefilling_np[0] = n == 128
        child.events.clear()
        m = child.prepare()
        if n == 128:
            assert child.prefix() is None
            assert child.events == []
        else:
            assert child.prefix() is not None
            assert m.seq_lens_cpu.item() == n
            assert m.max_cache_seq_len == n // 2
            assert child.events == ["submit", "submit"]


def test_child_cannot_consume_its_peers_metadata(child):
    first = child.prefix()
    peer = V41DecodeStage(1)
    child.ctx.ubatch_idx = 1
    child.prepare(peer)
    other = child.prepare(peer)
    second = child.prefix(peer)
    assert first is not None and second is not None
    assert first[0].data_ptr() != second[0].data_ptr()
    assert other.cos["rope"].data_ptr() != child.plane.cos["rope"].data_ptr()
    child.ctx.ubatch_idx = 0
    child.events.clear()
    assert child.prefix() is None
    assert not child.events


@pytest.mark.parametrize("name", ["state_cache", "ring", "folded"])
def test_source_write_rebinding_blocks_replay(child, name):
    attn = child.layer.self_attn
    attn.v41_impl.role.is_kv_source = True
    attn.long_kv_cache = child.ctx.no_compile_layers["other.long"]
    attn.indexer.k_cache = child.ctx.no_compile_layers["other.index"]
    attn.indexer.k_cache_folded = SimpleNamespace(kv_cache=torch.zeros(1))
    state = SimpleNamespace(kv_cache=torch.zeros(1))
    attn.compressor = SimpleNamespace(state_cache=state, _ring_pooled=torch.zeros(1))
    assert child.prefix() is not None
    if name == "state_cache":
        state.kv_cache = torch.zeros(1)
    elif name == "ring":
        attn.compressor._ring_pooled = torch.zeros(1)
    else:
        attn.indexer.k_cache_folded.kv_cache = torch.zeros(1)
    child.events.clear()
    assert child.prefix() is None
    assert not child.events


def test_metadata_replay_error_is_terminal(child):
    def failed_submission(graph):
        raise RuntimeError("metadata submission failed")

    child.runtime.NPUGraph.replay = failed_submission
    with pytest.raises(RuntimeError, match="metadata submission failed"):
        child.prepare()


@pytest.mark.parametrize("failure", ["capture", "replay", "cam"])
def test_no_retry_after_side_effects(child, failure):
    def fail(*args):
        child.events.append(failure)
        raise RuntimeError(failure)

    if failure == "capture":
        child.layer.self_attn.v41_impl.forward = fail
    elif failure == "replay":
        child.prefix()
        child.runtime.NPUGraph.replay = fail
    else:
        child.layer.mlp.run_experts = fail
    child.events.clear()
    with pytest.raises(RuntimeError, match=failure):
        child.forward()
    assert child.events == (["submit", "cam"] if failure == "cam" else [failure])
    assert not child.layer.mlp.requests
