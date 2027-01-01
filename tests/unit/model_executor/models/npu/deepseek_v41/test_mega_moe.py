# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Role/loader/protocol contracts for V4.1; hardware arithmetic is not tested."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from tests.unit.fakes.deepseek_v41 import (  # noqa: E402
    NativeLayer,
    NativeModel,
    config_for_role,
    install_fp4_experts,
    load_adapter,
)


@pytest.fixture
def contract(monkeypatch):
    return load_adapter(monkeypatch)


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_forty_layer_role_has_only_its_execution_weights(contract, role):
    config = config_for_role(role, engram=True)
    with torch.device("meta"):
        model = contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)
    parameters = dict(model.named_parameters())
    assert len(model.model.layers) == 40
    assert model.model.config.n_routed_experts == 384
    assert model.model.config.n_shared_experts == 1
    if role == "attention":
        assert "model.layers.1.engram.proj.weight" in parameters
        assert "model.layers.0.hc_ffn_fn" in parameters
        assert "model.layers.0.self_attn.wq.weight" in parameters
        assert "model.layers.0.mlp.shared_experts.down_proj.weight" in parameters
        assert not any(".mlp.experts." in name for name in parameters)
        assert model.model.decoder_replay_layers.window == 128
    else:
        assert [layer.layer_idx for layer in model.model.layers] == list(range(40))
        assert "model.layers.0.mlp.experts.weight" in parameters
        assert not any(
            ".self_attn." in n or ".engram." in n or ".hc_" in n for n in parameters
        )
        assert not any(".shared_experts." in n for n in parameters)
        assert model.model.decoder_replay_layers is None


@pytest.mark.parametrize(
    "connector,owns_shared",
    [("CAMP2pAFDConnector", True), ("CAMAsyncMegaAFDConnector", False)],
)
def test_same_v41_wrapper_loads_shared_experts_on_ffn_only_for_camp2p(
    contract, connector, owns_shared
):
    config = config_for_role("ffn", small=True)
    config.additional_config["afd"].update(
        connector=connector,
        compute_gate_on_attention=not owns_shared,
        **{"async": not owns_shared},
    )
    config.cache_config.swa_bounded_replay = False
    model = contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)
    layer = model.model.layers[0]
    assert (layer.mlp.shared_experts is not None) == owns_shared
    name = "layers.0.ffn.shared_experts.w1.weight"
    assert (name in model.load_weights([(name, torch.ones(1))])) == owns_shared


@pytest.mark.parametrize("enable_dbo,ubatch_size", [(True, 0), (False, 2)])
def test_mega_ubatches_replay_only_the_active_stage_rows(
    contract, enable_dbo, ubatch_size
):
    config = config_for_role(small=True, engram=True)
    config.parallel_config.use_ubatching = True
    config.parallel_config.enable_dbo = enable_dbo
    config.parallel_config.ubatch_size = ubatch_size
    config.parallel_config.prefill_context_parallel_size = 2
    model = contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)
    assert model.model.decoder_replay_layers.window == 128
    assert config.parallel_config.enable_dbo is enable_dbo
    assert config.parallel_config.ubatch_size == ubatch_size
    positions = torch.arange(4)
    states = (torch.arange(8).reshape(4, 2), torch.ones(4))

    def replay(rows):
        def forward(hidden, mix, positions, ids, *, num_late_aux, image_token_mask):
            return hidden[rows], mix[rows]

        return SimpleNamespace(forward=forward)

    for rows in ([1, 3], [0, 2]):
        layers = replay(rows)
        contract.context.additional_kwargs["afd_v41_stage"] = SimpleNamespace(
            decoder_replay_state=SimpleNamespace(layers=layers),
        )
        result = model.model(positions, positions, states)
        torch.testing.assert_close(result, (states[0][rows], states[1][rows]))


def test_mega_dbo_failed_replay_setup_releases_engram(contract, monkeypatch):
    config = config_for_role(small=True, engram=True)
    config.parallel_config.use_ubatching = config.parallel_config.enable_dbo = True

    def fail_replay(model, config):
        raise RuntimeError("decoder replay setup failed")

    monkeypatch.setattr(contract.native, "make_decoder_replay", fail_replay)
    with pytest.raises(RuntimeError, match="decoder replay setup failed"):
        contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)
    assert config.engram_config.offload_pool.closed


def test_dummy_hash_gate_has_distinct_valid_experts_for_every_token(contract):
    config = config_for_role(small=True)
    model = contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)
    table = model.state_dict()["model.layers.0.mlp.gate.tid2eid"]
    text = config.model_config.hf_config
    assert table.shape == (text.vocab_size, text.num_experts_per_tok)
    assert table.dtype == torch.int32
    assert (table >= 0).all() and (table < text.n_routed_experts).all()
    sorted_ids = table.sort(dim=1).values
    assert (sorted_ids[:, 1:] > sorted_ids[:, :-1]).all()


def test_mega_admits_v41_flash_with_its_own_geometry():
    from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (
        get_mega_model_spec,
    )

    config = config_for_role()
    spec = get_mega_model_spec(config)
    assert (spec.hidden_size, spec.intermediate_size, spec.num_experts, spec.top_k) == (
        5120,
        2304,
        384,
        6,
    )
    assert spec.activation_parameters == (10.0, 1.702, 1.0)
    config.model_config.hf_config.model_type = "deepseek_v4"
    with pytest.raises(ValueError, match="native FP4"):
        get_mega_model_spec(config)


def test_native_forward_inheritance_keeps_hc_and_replay_contract(contract):
    assert contract.adapter.AFDDeepseekV41DecoderLayer.forward is NativeLayer.forward
    assert contract.adapter.AFDDeepseekV41Model.forward is NativeModel.forward


@pytest.mark.parametrize("vision_layers", [0, 1])
@pytest.mark.parametrize("layer_idx", [0, 2])
def test_attention_gate_loads_native_optional_vision_bias(
    contract, vision_layers, layer_idx
):
    config = config_for_role(small=True)
    text = config.model_config.hf_config
    text.vision_n_layers = vision_layers
    proxy = contract.adapter.AFDDeepseekV41AttentionGateRemoteMoE(
        config=text,
        layer_idx=layer_idx,
        prefix=f"model.layers.{layer_idx}.mlp",
        vllm_config=config,
    )
    if vision_layers == 0:
        assert proxy.gate.bias_vl is None
        assert "bias_vl" not in dict(proxy.gate.named_parameters())
    else:
        weight = torch.arange(text.n_routed_experts, dtype=torch.float32)
        proxy.gate.load_state_dict({"bias_vl": weight}, strict=False)
        torch.testing.assert_close(proxy.gate.bias_vl, weight)
        assert proxy.gate.bias_vl.dtype == torch.float32
        assert not proxy.gate.bias_vl.requires_grad


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_native_loader_receives_original_names_and_tensor_objects(contract, role):
    config = config_for_role(role, small=True, engram=True)
    model = contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)
    supplied = [
        ("layers.0.attn.wq_a.weight", torch.ones(1)),
        ("layers.0.ffn.gate.weight", torch.ones(1)),
        ("layers.0.ffn.experts.0.w1.scale", torch.ones(1)),
        ("layers.0.ffn.shared_experts.w1.weight", torch.ones(1)),
        ("layers.0.hc_ffn_fn", torch.ones(1)),
        ("layers.1.engram.embed.weight", torch.ones(1)),
        ("head.weight", torch.ones(1)),
        ("aligner.w1.weight", torch.ones(1)),
        ("model.aligner.gate_up_proj.weight", torch.ones(1)),
        ("vision.layers.0.attn.qkv.weight", torch.ones(1)),
        ("model.vision.layers.0.attn.qkv.weight", torch.ones(1)),
        ("image_newline", torch.ones(1)),
        ("model.image_embedding.weight", torch.ones(1)),
        ("mtp.0.ffn.experts.0.w1.weight", torch.ones(1)),
        ("model.mtp.0.ffn.experts.0.w1.weight", torch.ones(1)),
    ]
    loaded = model.load_weights(iter(supplied))
    expected = {"layers.0.ffn.gate.weight", "head.weight"}
    if role == "ffn":
        expected.add("layers.0.ffn.experts.0.w1.scale")
    else:
        expected.update(
            {
                "layers.0.attn.wq_a.weight",
                "layers.0.ffn.shared_experts.w1.weight",
                "layers.0.hc_ffn_fn",
                "layers.1.engram.embed.weight",
            }
        )
    assert loaded == expected
    originals = dict(supplied)
    assert all(tensor is originals[name] for name, tensor in model.loaded_weights)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("tensor_parallel_size", 2, "TP1"),
        ("pipeline_parallel_size", 2, "PP1"),
        ("use_ubatching", True, "DBO"),
        ("prefill_context_parallel_size", 2, "PCP1"),
    ],
)
def test_ffn_execution_scope_is_explicit(contract, field, value, match):
    config = config_for_role("ffn", small=True)
    setattr(config.parallel_config, field, value)
    with pytest.raises(ValueError, match=match):
        contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)


def test_attention_transfers_each_shared_expert_to_recv(contract, monkeypatch):
    from afd_plugin.connectors.npu.async_mega import mega_weights

    config = config_for_role("attention", small=True)
    model = contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)
    layers = model.model.layers
    expected = {layer.layer_idx: layer.mlp.shared_experts for layer in layers}
    assert all(expert is not None for expert in expected.values())
    monkeypatch.setattr(mega_weights, "convert_shared_weights", lambda expert: expert)
    assert model.get_mega_expert_weights(0) == expected
    assert all(layer.mlp.shared_experts is None for layer in layers)


def test_ffn_exports_rank_local_weights_by_checkpoint_layer(contract, monkeypatch):
    from afd_plugin.model_executor.models.npu import deepseek_v4_mega

    config = config_for_role("ffn", small=True)
    model = contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)
    install_fp4_experts(monkeypatch, model, rank=1)
    # Isolate only the NPU format cast. Distinct source bytes identify each layer.
    monkeypatch.setattr(
        deepseek_v4_mega,
        "convert_expert_weights",
        lambda w1, w2, s1, s2, **kw: ((w1, s1.contiguous()), (w2, s2.contiguous())),
    )
    weights = model.get_mega_expert_weights(1)
    assert {layer: int(bank[0][0].flatten()[0]) for layer, bank in weights.items()} == {
        0: 0,
        1: 1,
        2: 2,
    }
    with pytest.raises(ValueError, match="contiguous experts"):
        model.get_mega_expert_weights(0)


def test_engram_async_dp_requires_local_or_shared_table(contract):
    config = config_for_role(small=True, engram=True)
    config.engram_config.dp_shared_memory = False
    contract.native.get_engram_dp_size = lambda: 2
    with pytest.raises(ValueError, match="Engram dp_shared_memory"):
        contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_opposite_role_is_never_constructed(contract, monkeypatch, role):
    def forbidden(*args, **kwargs):
        raise AssertionError("opposite execution role was constructed")

    if role == "attention":
        monkeypatch.setattr(contract.native.DeepseekV41MoE, "__init__", forbidden)
    else:
        monkeypatch.setattr(NativeLayer.attention_cls, "__init__", forbidden)
    config = config_for_role(role, small=True)
    contract.adapter.AFDDeepseekV41ForCausalLM(vllm_config=config)


def test_v41_decoder_passes_token_ids_and_router_input_to_mega(contract, monkeypatch):
    config = config_for_role(small=True)

    class Experts(nn.Module):
        def forward(
            self, hidden, *, router_logits, input_ids, attention_gate, shared_experts
        ):
            return (
                router_logits.to(hidden.dtype) * self.layer_idx
                + input_ids[:, None]
                + shared_experts(hidden)
            )

    monkeypatch.setattr(
        contract.mega, "build_expert", lambda *args, **kwargs: Experts()
    )
    layer = contract.adapter.AFDDeepseekV41DecoderLayer(
        vllm_config=config, prefix="model.layers.2"
    )
    hidden = torch.ones(3, 8, dtype=torch.bfloat16)
    ids = torch.arange(3)
    mix = torch.ones(3, 4)
    output, next_mix = layer(ids, hidden, mix, input_ids=ids)
    torch.testing.assert_close(output, hidden * 2 + ids[:, None])
    assert next_mix is mix
    gate_input = hidden.float() + 3
    output = layer.mlp(hidden, input_ids=ids, hidden_states_fp32=gate_input)
    torch.testing.assert_close(output, gate_input.to(hidden.dtype) * 2 + ids[:, None])


@pytest.mark.parametrize("valid", [0, 2])
def test_pcp_gate_sends_only_valid_rows_and_restores_physical_shape(
    contract, monkeypatch, valid
):
    config = config_for_role(small=True)
    config.parallel_config.prefill_context_parallel_size = 2
    ctx = SimpleNamespace(additional_kwargs={"afd_valid_rows": valid})
    monkeypatch.setattr(
        contract.native, "get_forward_context", lambda: ctx, raising=False
    )
    sent = []

    class Experts(nn.Module):
        def forward(self, hidden, *, router_logits, input_ids, **kwargs):
            sent.append((len(hidden), len(router_logits), input_ids.tolist()))
            return hidden + 1

    monkeypatch.setattr(contract.mega, "build_expert", lambda *a, **kw: Experts())
    gate = contract.adapter.AFDDeepseekV41AttentionGateRemoteMoE(
        config=config.model_config.hf_config,
        layer_idx=0,
        prefix="mlp",
        vllm_config=config,
    )
    hidden = torch.arange(24).reshape(3, 8).float()
    output = gate(hidden, input_ids=torch.arange(3), hidden_states_fp32=hidden)
    assert sent == [(valid, valid, list(range(valid)))]
    assert output.shape == hidden.shape
    torch.testing.assert_close(output[:valid], hidden[:valid] + 1)
    assert not output[valid:].count_nonzero()
