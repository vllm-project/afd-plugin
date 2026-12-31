# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-side admission tests for decode and DSpark verification graphs."""

from contextlib import nullcontext
from copy import copy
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
    monkeypatch.setattr(model, "current_ubatch_index", lambda: 0)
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

    def prepare(owner=stage, build=build, builders=(builder,)):
        ctx.attn_metadata = owner.prepare(
            batch, (table,), slots, (table,), builders, build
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
        build=build,
        builder=builder,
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


@pytest.fixture
def swa_builder(child, monkeypatch):
    from vllm_ascend.ops import rope_dsv4

    monkeypatch.setitem(rope_dsv4._ROPE_STATE.layer_info, "rope", ("cfg", ["swa"]))

    def build():
        m = child.build()["layer"]
        m.cache_kind = "swa"
        pos = child.batch.positions.float()
        data = {"cfg": {"swa": (pos.cos(), pos.sin())}}
        m.cos = rope_dsv4.RopeDataProxy(data)
        m.sin = rope_dsv4.RopeDataProxy(data, is_cos=False)
        return {"layer": m, "alias": m}

    return build


@pytest.mark.parametrize("fields", [("cos",), ("sin",), ("cos", "sin")])
def test_rebound_proxy_rebuilds_rope_before_eager_attention(
    child, swa_builder, monkeypatch, fields
):
    stage, peer = V41DecodeStage(0), V41DecodeStage(1)
    child.ctx.additional_kwargs["afd_v41_decode_stage"] = stage
    child.batch.positions.fill_(127)
    child.batch.seq_lens_np[0] = 128
    child.batch.seq_lens.fill_(128)
    for owner in (peer, stage):
        child.ctx.ubatch_idx = owner.index
        child.prepare(owner, swa_builder)
        captured = child.prepare(owner, swa_builder)
        assert child.prefix(owner) is not None

    # Both proxies survive while one or both captured destinations change.
    pair = captured.cos._data["cfg"]["swa"]
    captured.cos._data["cfg"]["swa"] = tuple(
        t.clone() if name in fields else t
        for name, t in zip(("cos", "sin"), pair, strict=True)
    )
    reads = []

    def eager(attn, positions, x, scale):
        m = child.ctx.attn_metadata["layer"]
        reads.append((m.cos["rope"], m.sin["rope"]))
        return 2 * x

    monkeypatch.setattr(type(child.layer.self_attn), "__call__", eager)
    for pos in (128, 129):
        child.batch.positions.fill_(pos)
        child.batch.seq_lens_np[0] = pos + 1
        child.batch.seq_lens.fill_(pos + 1)
        child.events.clear()
        child.ctx.ubatch_idx = 0
        child.prepare(stage, swa_builder)
        child.forward()
        ref = swa_builder()["layer"]
        assert len(reads) == 1
        torch.testing.assert_close(reads.pop(), (ref.cos["rope"], ref.sin["rope"]))
        assert not child.events
        child.ctx.ubatch_idx = 1
        child.prepare(peer, swa_builder)
        assert child.prefix(peer) is not None
        assert child.events == ["submit", "submit"]


def test_in_place_proxy_updates_keep_both_replays(child, swa_builder):
    stage = V41DecodeStage(0)
    child.prepare(stage, swa_builder)
    m = child.prepare(stage, swa_builder)
    assert child.prefix(stage) is not None
    for pos in (127, 128, 129):
        child.batch.positions.fill_(pos)
        ref = swa_builder()["layer"]
        m.cos["rope"].copy_(ref.cos["rope"])
        m.sin["rope"].copy_(ref.sin["rope"])
        child.events.clear()
        assert child.prepare(stage, swa_builder) is m
        assert child.prefix(stage) is not None
        assert child.events == ["submit", "submit"]


@pytest.mark.parametrize(
    "sequence,submissions",
    [
        ("AAA", [0, 1, 1]),
        ("ABBB", [0, 0, 1, 1]),
        ("ABCC", [0, 0, 0, 1]),
        ("AAB", [0, 1, 0]),
        ("AABA", [0, 1, 0, 1]),
    ],
)
@pytest.mark.parametrize("binding", ["positions", "stream", "builder"])
def test_only_stable_warmup_bindings_capture(child, binding, sequence, submissions):
    stage = V41DecodeStage(0)
    positions = {k: child.batch.positions.clone() for k in set(sequence)}
    builders = {k: copy(child.builder) for k in set(sequence)}
    captured = None
    for key, count in zip(sequence, submissions, strict=True):
        if binding == "positions":
            child.batch.positions = positions[key]
        elif binding == "stream":
            child.runtime.current_stream = lambda k=key: k
        builder = builders[key] if binding == "builder" else child.builder
        child.events.clear()
        result = child.prepare(stage, builders=(builder,))
        assert child.events == ["submit"] * count
        if count:
            if captured is None:
                captured = result
            assert result is captured
        else:
            assert result is not captured


@pytest.mark.parametrize(
    "change", ["stable", "tensor", "split", "replace", "swap", "add", "remove"]
)
def test_replay_requires_original_layer_to_plane_mapping(child, change):
    def build():
        m = child.build()["layer"]
        return {"layer": m, "alias": m, "other": copy(m)}

    stage = V41DecodeStage(0)
    child.prepare(stage, build)
    original = child.prepare(stage, build)
    md = child.ctx.attn_metadata
    if change == "tensor":
        md["alias"].slot_mapping = original.slot_mapping.clone()
    elif change == "split":
        md["alias"] = copy(original)
    elif change == "replace":
        md["other"] = copy(md["other"])
    elif change == "swap":
        md["layer"], md["other"] = md["other"], md["layer"]
    elif change == "add":
        md["new"] = original
    elif change == "remove":
        del md["alias"]
    child.batch.seq_lens_np[0] = 130
    child.events.clear()
    result = child.prepare(stage, build)
    if change == "stable":
        assert result is original
        assert md["alias"] is original and md["other"] is not original
        assert all(m.max_cache_seq_len == 65 for m in md.values())
        assert child.events == ["submit"]
    else:
        assert result is not original
        assert not child.events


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


@pytest.mark.parametrize(
    "rows, changes, eligible",
    [
        (2, {}, True),
        (7, {}, True),
        (8, {}, True),
        (9, {}, False),
        (1, {}, False),
        (2, {"is_dummy": True}, False),
        (2, {"num_scheduled_tokens": [2, 0]}, False),
        (2, {"num_tokens_after_padding": 4}, False),
        (2, {"seq_lens_np": [1, 12]}, False),
        (2, {"is_prefilling_np": [False, True]}, False),
    ],
)
def test_pd_graph_preserves_eager_for_unsupported_parents(rows, changes, eligible):
    from afd_plugin.model_executor.models.npu.v41_pd_graph import eligible_pd_decode

    batch = dict(
        num_reqs=rows,
        num_reqs_after_padding=rows,
        num_tokens=rows,
        num_tokens_after_padding=rows,
        is_dummy=False,
        num_scheduled_tokens=[1] * rows,
        is_prefilling_np=[False] * rows,
        seq_lens_np=[32] * rows,
    )
    assert eligible_pd_decode(SimpleNamespace(**(batch | changes))) is eligible


@pytest.mark.parametrize(
    "changes",
    [
        {
            "num_scheduled_tokens": [1, 5, 5],
            "num_tokens": 11,
            "num_tokens_after_padding": 11,
        },
        {"query_start_loc_np": [0, 4, 10, 15]},
        {"num_tokens_after_padding": 16},
        {"is_prefilling_np": [False, True, False]},
        {"seq_lens_np": [128, 5, 130]},
        {"num_reqs_after_padding": 4},
        {"positions": torch.zeros(14)},
    ],
)
def test_pd_dspark_checks_entire_query_before_single_submit(changes):
    from afd_plugin.model_executor.models.npu.v41_pd_graph import eligible_pd_decode

    data = dict(
        num_reqs=3,
        num_reqs_after_padding=3,
        num_tokens=15,
        num_tokens_after_padding=15,
        is_dummy=False,
        num_scheduled_tokens=[5] * 3,
        query_start_loc_np=[0, 5, 10, 15],
        is_prefilling_np=[False] * 3,
        seq_lens_np=[128, 129, 130],
    )
    batch = SimpleNamespace(**data)
    assert eligible_pd_decode(batch, 5, single=True)
    assert eligible_pd_decode(batch, 5)
    assert not eligible_pd_decode(batch)
    assert not eligible_pd_decode(batch, 4, single=True)
    assert not eligible_pd_decode(SimpleNamespace(**(data | changes)), 5, single=True)


def test_pd_mix_handoff_requires_adjacent_live_producer():
    from afd_plugin.model_executor.models.npu.v41_pd_graph import _MixHandoff

    a, b = _MixHandoff(), _MixHandoff()
    mix = torch.arange(3)
    a.publish(3, mix)
    assert not b.take(4, mix)
    assert a.take(4, mix)
    assert not a.take(4, mix)
    a.publish(3, mix)
    assert not a.take(5, mix)
    assert not a.take(4, mix)
    a.publish(3, mix)
    a.reset()
    assert not a.take(4, mix)
    a.publish(3, mix)
    assert not a.take(4, mix.view_as(mix))


def test_pd_borrowed_mix_rejects_new_tensor_or_rebound_storage():
    from afd_plugin.model_executor.models.npu.v41_pd_graph import _Prefix

    mix = torch.arange(3)
    source = mix.clone()
    prefix = _Prefix((), None, (None, mix, None), ())
    assert prefix.accepts_mix(source, False)
    prefix.borrowed_mix_ptr = mix.data_ptr()
    assert prefix.accepts_mix(mix, True)
    assert not prefix.accepts_mix(mix, False)
    assert not prefix.accepts_mix(mix.view_as(mix), True)
    assert not prefix.accepts_mix(source, True)
    mix.set_(source)
    assert not prefix.accepts_mix(mix, True)


@pytest.mark.parametrize("dspark, dbo", [(True, True), (False, False)])
def test_pd_opt_in_preserves_speculative_and_serial_schedules(monkeypatch, dspark, dbo):
    from afd_plugin.model_executor.models.npu.v41_pd_graph import enable_pd_graphs

    monkeypatch.setenv("AFD_V41_PD_GRAPH", "1")
    monkeypatch.setenv("AFD_V41_P27_ORDERED_SUBMIT", "1")
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark") if dspark else None,
        parallel_config=SimpleNamespace(enable_dbo=dbo, num_ubatches=2, ubatch_size=2),
        model_config=SimpleNamespace(enforce_eager=True),
    )
    assert not enable_pd_graphs(config)
