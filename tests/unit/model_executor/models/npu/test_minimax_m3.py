# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""MiniMax role construction, loading and runner seams on a CPU host."""

import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tests.unit.fakes.minimax_m3 import (  # noqa: E402
    load_adapter,
    minimax_config,
)
from tests.unit.fakes.stub_modules import drop_new_modules  # noqa: E402
from tests.unit.fakes.weights import OneShotWeights  # noqa: E402


@pytest.fixture
def host(monkeypatch):
    before = set(sys.modules)
    try:
        with monkeypatch.context() as scoped:
            yield load_adapter(scoped)
    finally:
        drop_new_modules(before, ("afd_plugin.model_executor", "afd_plugin.connectors"))


@pytest.fixture(params=("text", "vl"))
def build_model(request, host):
    multimodal = request.param == "vl"
    name = (
        "AFDMiniMaxM3SparseForConditionalGeneration"
        if multimodal
        else "AFDMiniMaxM3SparseForCausalLM"
    )

    def build(role, **options):
        return getattr(host.adapter, name)(
            vllm_config=minimax_config(role=role, multimodal=multimodal, **options)
        )

    return build


@pytest.mark.parametrize("role", ("attention", "ffn"))
def test_only_attention_constructs_vocabulary_and_final_norm(build_model, role):
    model = build_model(role)
    inner = model.afd_inner_model()
    language_model = getattr(model, "language_model", model)
    if role == "attention":
        assert isinstance(inner.embed_tokens, torch.nn.Embedding)
        assert isinstance(inner.norm, torch.nn.LayerNorm)
        assert isinstance(language_model.lm_head, torch.nn.Linear)
    else:
        assert isinstance(inner.embed_tokens, torch.nn.Identity)
        assert isinstance(inner.norm, torch.nn.Identity)
        assert isinstance(language_model.lm_head, torch.nn.Identity)


@pytest.mark.parametrize("role", ("attention", "ffn"))
def test_wrappers_load_only_their_role_weights_once(build_model, role):
    model = build_model(role)
    attention = (
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.layers.0.self_attn.qkv_proj.weight",
        "model.layers.0.self_attn.index_k_proj.weight",
        "model.layers.0.self_attn.k_scale",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
    )
    ffn = (
        "model.layers.0.mlp.gate_up_proj.weight",
        "model.layers.1.block_sparse_moe.gate.weight",
        "model.layers.1.block_sparse_moe.experts.0.w1.weight",
        "model.layers.1.block_sparse_moe.experts.0.w2.weight_scale_inv",
        "model.layers.1.block_sparse_moe.shared_experts.gate_up_proj.weight",
        "model.layers.1.block_sparse_moe.e_score_correction_bias",
    )
    discarded = (
        "model.vision_tower.proj.weight",
        "model.multi_modal_projector.linear_1.weight",
        "model.patch_merge_mlp.fc1.weight",
        "model.mtp.layers.0.weight",
    )
    # Both native text and nested VL checkpoint prefixes go through the real
    # wrapper's load_weights method, including the Attention-only vocabulary.
    names = [
        prefix + name
        for prefix in ("", "language_model.")
        for name in (*attention, *ffn, *discarded)
    ]
    expected = attention if role == "attention" else ffn
    assert model.load_weights(OneShotWeights(names)) == {
        prefix + name for prefix in ("", "language_model.") for name in expected
    }


def test_both_wrappers_serve_dense_and_moe_ffn_layers(build_model):
    model = build_model("ffn")
    hidden = torch.ones(2, 8)
    assert model.afd_requires_attention_routing is False
    assert model.afd_requires_input_ids is False
    assert model.get_experts_layer_indices() == (1,)
    torch.testing.assert_close(model.compute_ffn_output(hidden, 0), hidden + 1)
    torch.testing.assert_close(model.compute_ffn_output(hidden, 1), hidden + 2)


def test_attention_layers_use_the_real_parameter_free_proxy(build_model, host):
    model = build_model("attention")
    inner = model.afd_inner_model()
    hidden = torch.ones(2, 8)
    proxies = (inner.layers[0].mlp, inner.layers[1].block_sparse_moe)
    for proxy in proxies:
        assert isinstance(proxy, host.proxy)
        assert list(proxy.parameters()) == []
        torch.testing.assert_close(proxy(hidden), hidden + 10)
    assert [metadata.layer_idx for _, metadata in host.transport.messages] == [0, 1]


def test_loading_an_unknown_decoder_stage_fails(build_model):
    model = build_model("ffn")
    with pytest.raises(RuntimeError, match="unclassified MiniMax-M3 checkpoint weight"):
        model.load_weights(OneShotWeights(["model.layers.0.unknown.weight"]))


@pytest.mark.parametrize(
    ("options", "message"),
    (
        (
            {"compute_gate_on_attention": True},
            "requires compute_gate_on_attention=false",
        ),
        ({"use_sequence_parallel_moe": True}, "does not support sequence-parallel MoE"),
        ({"enable_eplb": True}, "does not support EPLB"),
        ({"pipeline_parallel_size": 2}, "does not support pipeline parallelism"),
        (
            {"speculative_config": SimpleNamespace(method="eagle3")},
            "does not support speculative decoding",
        ),
        ({"lora_config": SimpleNamespace()}, "does not support LoRA"),
    ),
)
def test_unsupported_modes_fail_during_construction(build_model, options, message):
    with pytest.raises(RuntimeError, match=message):
        build_model("attention", **options)


def test_constructors_reject_non_npu_platforms(build_model, host, monkeypatch):
    monkeypatch.setattr(host.adapter.current_platform, "device_type", "cuda")
    with pytest.raises(RuntimeError, match="supports Ascend NPU only"):
        build_model("attention")


@pytest.mark.parametrize("role", ("attention", "ffn"))
@pytest.mark.parametrize("flag", ("enable_dbo", "use_ubatching"))
def test_dbo_and_ubatching_fail_during_construction(build_model, role, flag):
    with pytest.raises(RuntimeError, match="does not support DBO or ubatching"):
        build_model(role, **{flag: True})


def test_vl_ffn_has_no_vision_parameters(host):
    model = host.adapter.AFDMiniMaxM3SparseForConditionalGeneration(
        vllm_config=minimax_config(role="ffn", multimodal=True)
    )
    assert isinstance(model.vision_tower, torch.nn.Identity)
    assert list(model.vision_tower.parameters()) == []
