# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU role ownership and bundle exports; no Device execution is simulated."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

pytest.importorskip("vllm")

from afd_plugin.compat.npu.forward_context import get_afd_parent_rows  # noqa: E402
from afd_plugin.compat.patches.npu.v41_dbo import uses_private_engram_dbo  # noqa: E402
from afd_plugin.model_executor.ffn.npu.expert_weights import (  # noqa: E402
    expert_weight_bundle,
    release_routed_expert_weights,
)
from afd_plugin.model_executor.models._weight_utils import (  # noqa: E402
    ATTENTION_ROLE,
    BOTH_ROLES,
    FFN_ROLE,
    filter_role_weights,
    layer_weight_path,
)
from afd_plugin.model_executor.models.npu.v41_numeric_policy import (  # noqa: E402
    SHORT_PREFILL_TILE,
    V41NumericPolicy,
    supports_stable_v41_routing,
)
from tests.unit.fakes.async_ffn import load_host_module  # noqa: E402
from tests.unit.fakes.vllm_config import npu_v41_dbo_config  # noqa: E402


@pytest.fixture
def draft_loader(monkeypatch):
    class NativeDraft(torch.nn.Module):
        def load_weights(self, weights):
            return {name for name, _ in weights}

    native = SimpleNamespace(
        DeepseekV41DSparkModel=torch.nn.Module,
        DSparkDeepseekV41ForCausalLM=NativeDraft,
    )
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.models.deepseek_v41", SimpleNamespace(dspark=native)
    )
    module = load_host_module(
        monkeypatch, "afd_plugin.model_executor.models.npu.deepseek_v41_dspark"
    )
    model = module.AFDV41DraftExperts.__new__(module.AFDV41DraftExperts)
    torch.nn.Module.__init__(model)
    model.model = SimpleNamespace(num_dspark_layers=1)
    model.config = SimpleNamespace(n_routed_experts=2)
    return model


@pytest.mark.parametrize("stage", ["ffn", "mlp"])
def test_draft_loads_only_routed_expert_weights_and_scales(draft_loader, stage):
    keys = {
        f"mtp.0.{stage}.experts.{expert}.w{proj}.{kind}"
        for expert in range(2)
        for proj in (1, 2, 3)
        for kind in ("weight", "scale")
    }
    other = {
        "layers.0.ffn.experts.0.w1.weight",
        "mtp.0.ffn.shared_experts.w1.weight",
        "mtp.0.ffn.gate.weight",
        "mtp.0.attn.wq_a.weight",
    }
    assert draft_loader.load_weights((k, None) for k in keys | other) == keys


@pytest.mark.parametrize("keys", [[], ["mtp.0.ffn.experts.0.w1.weight"]])
def test_draft_rejects_incomplete_expert_weights(draft_loader, keys):
    with pytest.raises(ValueError, match="incomplete V4.1 draft"):
        draft_loader.load_weights((k, None) for k in keys)


def test_draft_rejects_duplicate_shard_alias(draft_loader):
    keys = ["mtp.0.ffn.experts.0.w1.weight", "mtp.0.mlp.experts.0.gate_proj.weight"]
    with pytest.raises(ValueError, match="Duplicate"):
        draft_loader.load_weights((key, None) for key in keys)


@pytest.mark.parametrize("sources", [1, 3])
def test_draft_cache_uses_distinct_physical_slots(monkeypatch, sources):
    pytest.importorskip("vllm_ascend")
    from vllm_ascend.core import kv_cache_config_builder as builder
    from vllm_ascend.models.deepseek_v41 import cache_config as cache

    from afd_plugin.model_executor.models.npu.deepseek_v41_dspark import (
        install_draft_cache_grouping,
    )

    monkeypatch.setattr(cache, "uses_a5_packed_cache", lambda: True)
    specs = {}
    for layer in range(sources):
        prefix = f"model.layers.{layer}.self_attn"
        specs[prefix + ".long_kv_cache"] = cache.make_mla_cache_spec(
            block_size=128, head_size=512, compress_ratio=4
        )
        specs[prefix + ".indexer.k_cache"] = cache.make_index_cache_spec(
            block_size=128, head_size=128, compress_ratio=4
        )
    drafts = [f"mtp.{i}.self_attn.swa_cache" for i in range(3)]
    for name in drafts + [f"model.layers.{i}.self_attn.swa_cache" for i in range(3)]:
        specs[name] = cache.make_swa_cache_spec(
            block_size=128,
            window_size=128,
            head_size=512,
            dtype=torch.bfloat16,
            cache_dtype="auto",
        )
    monkeypatch.setattr(builder, "group_cache_specs", cache.group_cache_specs)
    install_draft_cache_grouping()
    install_draft_cache_grouping()
    grouped = builder.group_cache_specs(specs)
    if sources == 3:
        assert grouped == cache.group_cache_specs(specs)
    groups = cache.make_cache_groups(grouped)
    _, slots = cache._get_worker_layer_tuples(groups)
    assert sorted(name for slot in slots for name in slot) == sorted(specs)
    assert all(len(set(slot).intersection(drafts)) <= 1 for slot in slots)


@pytest.fixture
def adapter():
    # Execute real adapter methods without importing the native NPU runtime.
    path = (
        Path(__file__).resolve().parents[5]
        / "afd_plugin/model_executor/models/npu/deepseek_v41.py"
    )
    tree = ast.parse(path.read_text())
    body = [
        node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    ]
    native = SimpleNamespace(
        DeepseekV41DecoderLayer=torch.nn.Module,
        DeepseekV41Attention=torch.nn.Module,
        DeepseekV41Model=torch.nn.Module,
        AscendDeepseekV41LLMForCausalLM=torch.nn.Module,
        DeepseekV41MoE=torch.nn.Module,
    )
    namespace = dict(
        uses_private_engram_dbo=uses_private_engram_dbo,
        torch=torch,
        nn=torch.nn,
        native=native,
        AscendDeepseekV41ForCausalLM=torch.nn.Module,
        expert_weight_bundle=expert_weight_bundle,
        release_routed_expert_weights=release_routed_expert_weights,
        layer_weight_path=layer_weight_path,
        filter_role_weights=filter_role_weights,
        ATTENTION_ROLE=ATTENTION_ROLE,
        FFN_ROLE=FFN_ROLE,
        BOTH_ROLES=BOTH_ROLES,
        get_afd_parent_rows=get_afd_parent_rows,
        SHORT_PREFILL_TILE=SHORT_PREFILL_TILE,
        V41NumericPolicy=V41NumericPolicy,
    )
    tree = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *body,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


@pytest.mark.parametrize(
    "version, topology", [("v1", None), ("v2", "pa"), ("v2", "mixed")]
)
def test_eager_routing_is_independent_of_transport(version, topology):
    config = npu_v41_dbo_config()
    extra = config.additional_config["afd"]["connector_extra_config"]
    extra["cam_version"] = version
    if topology:
        extra["attention_topology"] = topology
    for dbo in (True, False):
        config.parallel_config.enable_dbo = dbo
        assert supports_stable_v41_routing(config, torch.bfloat16)
        assert not supports_stable_v41_routing(config, torch.float16)
    config.speculative_config = SimpleNamespace(method="dspark")
    assert not supports_stable_v41_routing(config, torch.bfloat16)


@pytest.mark.parametrize("prefix", ["", "model.", "language_model.model."])
@pytest.mark.parametrize(
    "key,roles",
    [
        ("layers.1.ffn.experts.383.w2.scale", FFN_ROLE),
        ("layers.0.mlp.experts.0.w1.weight", FFN_ROLE),
        ("layers.1.ffn.shared_experts.w1.weight", ATTENTION_ROLE),
        ("layers.1.engram.embed.weight", ATTENTION_ROLE),
        ("layers.1.attn.wq_a.weight", ATTENTION_ROLE),
        ("layers.1.hc_ffn_fn", ATTENTION_ROLE),
        ("layers.1.ffn.gate.bias_vl", BOTH_ROLES),
        ("layers.0.ffn.gate.tid2eid", BOTH_ROLES),
        ("vision.patch.weight", ATTENTION_ROLE),
        ("embed.weight", ATTENTION_ROLE),
    ],
)
def test_checkpoint_ownership(adapter, prefix, key, roles):
    assert adapter._checkpoint_weight_roles(prefix + key) == roles


@pytest.fixture
def export_model(adapter):
    cls = adapter.AFDDeepseekV41ForCausalLM
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.language_model = SimpleNamespace(model=SimpleNamespace(layers=[]))
    return model


@pytest.mark.parametrize("local_experts", [192, 384])
def test_layer_ids_and_local_expert_axis_are_preserved(export_model, local_experts):
    layers = export_model.language_model.model.layers
    for layer_id in (0, 2, 1):
        moe = torch.nn.Module()
        moe.routed_scaling_factor = 1.5
        moe.experts = SimpleNamespace(
            routed_experts=SimpleNamespace(
                w13_weight=torch.zeros(local_experts, 8, 12, dtype=torch.bfloat16),
                w2_weight=torch.zeros(local_experts, 6, 8, dtype=torch.bfloat16),
                activation=SimpleNamespace(value="silu"),
                dynamic_eplb=False,
            ),
            moe_config=SimpleNamespace(
                swiglu_limit=10.0,
                swiglu_alpha=None,
                swiglu_beta=None,
                activation_situ_beta=None,
                activation_situ_linear_beta=None,
            ),
        )
        layers.append(SimpleNamespace(layer_idx=layer_id, mlp=moe))
    bundles = export_model.get_expert_weight_bundles()
    assert export_model.get_experts_layer_indices() == (0, 2, 1)
    assert list(bundles) == [0, 2, 1]
    for layer_id, bundle in bundles.items():
        assert bundle.layer_idx == layer_id
        assert bundle.num_local_experts == local_experts
        assert bundle.swiglu_limit == 10.0
        assert bundle.routed_scaling_factor == 1.5
        assert bundle.shared_experts is False
        layer = next(layer for layer in layers if layer.layer_idx == layer_id)
        assert bundle.w13 is layer.mlp.experts.routed_experts.w13_weight


def test_attention_has_no_routed_weight_bundles(export_model):
    export_model.language_model.model.layers = [
        SimpleNamespace(layer_idx=1, mlp=object())
    ]
    assert export_model.get_experts_layer_indices() == ()
    assert export_model.get_expert_weight_bundles() == {}


def test_served_model_retires_only_the_requested_routed_layers(export_model):
    layers = export_model.language_model.model.layers
    routes = []
    for layer_id in (0, 1):
        routed = SimpleNamespace(
            w13_weight=torch.ones(2, 4, 8, dtype=torch.bfloat16),
            w2_weight=torch.ones(2, 8, 4, dtype=torch.bfloat16),
        )
        moe = torch.nn.Module()
        moe.experts = SimpleNamespace(routed_experts=routed)
        layers.append(SimpleNamespace(layer_idx=layer_id, mlp=moe))
        routes.append(routed)

    export_model.release_expert_weight_layers((0,))

    assert routes[0].w13_weight is None
    assert routes[0].w2_weight is None
    assert routes[1].w13_weight is not None
    assert routes[1].w2_weight is not None


def test_decoder_constructor_does_not_allocate_native_routed_experts(adapter):
    class NativeDecoder(torch.nn.Module):
        def __init__(self, vllm_config, prefix):
            raise AssertionError("must not allocate native experts on A")

    # The actual adapter constructor initializes Module, not its native parent.
    constructor = adapter.AFDDeepseekV41DecoderLayer.__init__
    namespace = constructor.__globals__
    native = namespace["native"]
    native.DeepseekV41Attention = lambda **kwargs: SimpleNamespace(
        wo_b=SimpleNamespace()
    )
    adapter.AFDDeepseekV41DecoderLayer.attention_cls = native.DeepseekV41Attention
    native.RMSNorm = lambda *args, **kwargs: torch.nn.Identity()
    native._engram_enabled_for_runtime = lambda *args: False
    namespace["AFDDeepseekV41MoE"] = lambda **kwargs: SimpleNamespace(
        layer_idx=kwargs["layer_idx"]
    )
    config = SimpleNamespace(
        hidden_size=8,
        rope_parameters={"original_max_position_embeddings": 32},
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
    )
    vllm_config = SimpleNamespace(
        additional_config={},
        cache_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, use_sequence_parallel_moe=False
        ),
    )
    # Rebind the real constructor to a base that requires native arguments.
    cls = type(
        "Decoder",
        (NativeDecoder,),
        {
            "__init__": constructor,
            "attention_cls": staticmethod(native.DeepseekV41Attention),
        },
    )
    layer = cls(vllm_config, "model.layers.2", config=config)
    assert layer.layer_idx == layer.mlp.layer_idx == 2
    assert layer.engram is None
    assert layer.hc_ffn_fn.shape == (24, 32)

    config.num_hidden_layers = 3
    draft = cls(vllm_config, "mtp.2", config=config, is_draft_layer=True)
    assert draft.layer_idx == 2
    assert draft.mlp.layer_idx == 5
    assert draft.engram is None


@pytest.mark.parametrize("uses_hash", [False, True])
@pytest.mark.parametrize("tokens", [0, 3])
def test_native_vision_and_hash_routes_are_forwarded_once(
    monkeypatch, uses_hash, tokens
):
    pytest.importorskip("vllm_ascend")
    from afd_plugin.model_executor.models.npu import deepseek_v41 as module

    obj = module.AFDDeepseekV41MoE.__new__(module.AFDDeepseekV41MoE)
    torch.nn.Module.__init__(obj)
    obj.config = SimpleNamespace(
        scoring_func="sqrtsoftplus",
        n_routed_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        image_sentinel_base_id=5,
    )
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]]).repeat(tokens, 1)

    class Gate(torch.nn.Module):
        def forward(self, x):
            return logits

    obj.gate = Gate()
    obj.gate.bias_vl = torch.tensor([8.0, 0.0, 0.0, 0.0])
    obj.gate.e_score_correction_bias = (
        None if uses_hash else torch.tensor([0.0, 5.0, 0.0, 0.0])
    )
    obj.gate.tid2eid = torch.tensor([[3, 0]] * 10) if uses_hash else None
    obj.shared_experts = torch.nn.Identity()
    calls = []

    def remote(x, **kwargs):
        calls.append(kwargs)
        return x + kwargs["shared_experts"](x)

    obj.experts = remote
    monkeypatch.setattr(
        torch.ops.vllm, "afd_balance_routing_ids_", lambda *args: None, raising=False
    )
    ids = torch.tensor([1, 5, -1], dtype=torch.int64)[:tokens]
    x = torch.ones(tokens, 8)
    output = obj(x, input_ids=ids, already_sequence_parallel=True)
    assert torch.equal(output, x * 2)
    assert len(calls) == 1
    weights, experts = calls[0]["attention_routing"]
    assert weights.shape == experts.shape == (tokens, 2)
    torch.testing.assert_close(weights.sum(-1), torch.full((tokens,), 1.5))
    if tokens:
        assert experts[1, 0] == 0  # Image route uses bias_vl, not text hash.
        assert experts[0].tolist() == ([3, 0] if uses_hash else [1, 3])
        scores = torch.nn.functional.softplus(logits).sqrt().gather(1, experts)
        torch.testing.assert_close(weights, scores / scores.sum(-1, keepdim=True) * 1.5)


@pytest.mark.parametrize("precomputed", [False, True])
def test_cam_runner_preserves_routes_and_shared_expert_once(monkeypatch, precomputed):
    from vllm.forward_context import override_forward_context

    from afd_plugin.connectors.npu.async_cam_runtime import (
        async_cam_dbo,
        async_cam_layout,
    )
    from afd_plugin.model_executor.ffn.npu import remote

    obj = remote.AFDAsyncCAMMoERunner.__new__(remote.AFDAsyncCAMMoERunner)
    torch.nn.Module.__init__(obj)
    obj.layer_idx = 2
    obj.use_sequence_parallel_moe = False
    obj.routed_experts = SimpleNamespace()
    x = torch.ones(3, 8)
    weights = torch.full((3, 2), 0.75)
    ids = torch.tensor([[0, 383]] * 3)
    calls: list[tuple[str, dict | None]] = []
    gate_calls = []

    def route(*args):
        gate_calls.append(args)
        return weights, ids

    def prepare(h, w, i, unused, **kwargs):
        assert h is x and w is weights and i is ids
        layout = async_cam_layout.CAMDispatchLayout(
            3, 3, slice(0, 3), False, False, 0, 1
        )
        return async_cam_layout.CAMDispatchPayload(h, w, i, None, layout)

    def send(connector, h, context, **kwargs):
        calls.append(("send", kwargs))

        def receive():
            calls.append(("receive", None))
            return h * 3

        return receive

    def shared(h):
        calls.append(("shared", None))
        return h * 2

    monkeypatch.setattr(remote, "_cam_gate_topk", route)
    monkeypatch.setattr(
        remote, "maybe_apply_dbo_yield", lambda *a, **kw: calls.append(("yield", None))
    )
    monkeypatch.setattr(async_cam_layout, "prepare_cam_dispatch_payload", prepare)
    monkeypatch.setattr(
        async_cam_layout, "restore_cam_dispatch_output", lambda output, layout: output
    )
    monkeypatch.setattr(async_cam_dbo, "send_async_cam_remote_call", send)
    metadata = SimpleNamespace(stage_idx=0, connector=object())
    extra = {"afd_metadata": metadata, "afd_valid_rows": 0}
    with override_forward_context(SimpleNamespace(additional_kwargs=extra)):
        output = obj.forward(
            x,
            x,
            attention_gate=object(),
            shared_experts=shared,
            attention_routing=(weights, ids) if precomputed else None,
        )
    sent = calls[0][1]
    assert sent is not None
    layout = sent["dispatch_layout"]
    assert layout.local_tokens == 3
    assert layout.valid_local_tokens == (0 if precomputed else 3)
    assert len(gate_calls) == (0 if precomputed else 1)
    assert [name for name, _ in calls] == ["send", "shared", "yield", "receive"]
    assert sent["topk_weights"] is weights
    assert sent["topk_ids"] is ids
    torch.testing.assert_close(output, x * 5)


@pytest.mark.parametrize("total_layers", [3, 43, 61])
def test_layer_id_limit_uses_model_domain(export_model, total_layers):
    export_model.config = SimpleNamespace(num_hidden_layers=total_layers)
    # The registered set can be sparse and must not define the global ID domain.
    export_model.language_model.model.layers = []
    assert export_model.get_ffn_layer_id_limit() == total_layers
