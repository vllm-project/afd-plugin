# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import torch
    from torch import nn
else:
    torch = pytest.importorskip("torch")
    nn = torch.nn
pytest.importorskip("vllm")
from torch import nn  # noqa: E402
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers import fused_moe  # noqa: E402

from afd_plugin.config import DEEPEP_M2N_CONNECTOR, AFDConfig  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import qwen3_moe as adapter  # noqa: E402
from tests.unit.fakes.model_layers import stage_type as _stage_type  # noqa: E402
from tests.unit.fakes.platform import use_cpu_moe_factory  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

NUM_LAYERS = 2


def _model_config(
    *,
    layer_count: int = 48,
    mlp_only_layers: list[int] | None = None,
    decoder_sparse_step: int = 1,
):
    config = SimpleNamespace(
        attention_bias=False,
        decoder_sparse_step=decoder_sparse_step,
        head_dim=8,
        hidden_act="silu",
        hidden_size=16,
        intermediate_size=32,
        max_position_embeddings=4096,
        mlp_only_layers=mlp_only_layers or [],
        moe_intermediate_size=16,
        norm_topk_prob=True,
        num_attention_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        num_hidden_layers=layer_count,
        num_key_value_heads=1,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        tie_word_embeddings=False,
        vocab_size=128,
    )
    config.get_text_config = lambda: config
    return SimpleNamespace(
        cache_config=None,
        lora_config=None,
        model_config=SimpleNamespace(hf_config=config, hf_text_config=config),
        parallel_config=SimpleNamespace(
            enable_eplb=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            use_sequence_parallel_moe=False,
        ),
        quant_config=None,
        speculative_config=None,
    )


def _platform(*, is_cuda: bool, device_type: str = "cuda") -> SimpleNamespace:
    return SimpleNamespace(device_type=device_type, is_cuda=lambda: is_cuda)


def _set_tp_size(monkeypatch: pytest.MonkeyPatch, tp_size: int) -> None:
    group = SimpleNamespace(world_size=tp_size, rank_in_group=0)
    monkeypatch.setattr(parallel_state, "_TP", group)


@pytest.fixture
def attention_config(monkeypatch: pytest.MonkeyPatch):
    """Config of a CUDA Attention rank whose vLLM model builds on CPU."""
    use_cpu_moe_factory(monkeypatch)
    single_rank = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=True,
        device_group=SimpleNamespace(size=lambda: 1),
    )
    monkeypatch.setattr(parallel_state, "_PP", single_rank)
    monkeypatch.setattr(parallel_state, "_EP", single_rank)
    _set_tp_size(monkeypatch, 1)
    for module in (adapter, remote):
        monkeypatch.setattr(module, "current_platform", _platform(is_cuda=True))
    # vLLM's attention backend needs a GPU.
    attention = partial(_stage_type("attention"), {"attention": []})
    monkeypatch.setattr(adapter.native, "Qwen3MoeAttention", attention)
    hf_config = _model_config(layer_count=NUM_LAYERS).model_config.hf_config
    config = attention_moe_vllm_config(
        hf_config=hf_config, hf_text_config=hf_config, head_dtype=torch.float32
    )
    with set_current_vllm_config(config):
        yield config


def test_attention_builds_vllm_model_with_weightless_remote_experts(
    attention_config,
) -> None:
    """Attention builds vLLM's whole model; only the experts are remote: they
    hold no weights and register like native MoE layers.

    Why: Attention routes with the checkpoint's gate; FFN owns every expert.
    """
    model = adapter.AFDQwen3MoeForCausalLM(vllm_config=attention_config)

    assert set(dict(model.named_parameters())) == {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        *(
            f"model.layers.{layer_idx}.{name}.weight"
            for layer_idx in range(NUM_LAYERS)
            for name in (
                "self_attn",
                "mlp.gate",
                "input_layernorm",
                "post_attention_layernorm",
            )
        ),
    }
    assert [list(experts.buffers()) for experts in model.moe_layers] == [[], []]
    assert model.num_logical_experts == model.num_local_physical_experts == 8
    assert model.get_experts_layer_indices() == (0, 1)


def test_attention_loads_every_checkpoint_weight_but_the_experts(
    attention_config,
) -> None:
    """vLLM's loader fills every Attention parameter and skips the experts.

    Why: the remote experts hold no weights, so an expert weight that reached
    them would fail the load.
    """
    model = adapter.AFDQwen3MoeForCausalLM(vllm_config=attention_config)
    parameters = dict(model.named_parameters())
    weights = {name: torch.rand(value.shape) for name, value in parameters.items()}
    expert = "model.layers.0.mlp.experts.0.gate_proj.weight"

    loaded = model.load_weights([(expert, torch.rand(16, 16)), *weights.items()])

    assert loaded == set(weights)
    for name, value in parameters.items():
        assert torch.equal(value, weights[name]), name


@pytest.mark.parametrize(
    ("tp_size", "sequence_parallel"), [(1, False), (2, True)], ids=["tp1", "tp2"]
)
def test_attention_tp_ranks_send_their_own_slice(
    monkeypatch: pytest.MonkeyPatch,
    attention_config,
    tp_size: int,
    sequence_parallel: bool,
) -> None:
    """At Attention TP > 1 every MoE block is sequence-parallel.

    Why: TP peers hold the same tokens, so each must send a disjoint slice.
    """
    _set_tp_size(monkeypatch, tp_size)

    model = adapter.AFDQwen3MoeForCausalLM(vllm_config=attention_config)

    assert [layer.mlp.is_sequence_parallel for layer in model.model.layers] == [
        sequence_parallel
    ] * NUM_LAYERS


@pytest.mark.parametrize(
    ("tp_size", "outcome"),
    [
        (1, nullcontext()),
        (16, pytest.raises(ValueError, match="greater than the number of experts")),
    ],
    ids=["built", "native-error"],
)
def test_attention_restores_vllm_experts_factory(
    monkeypatch: pytest.MonkeyPatch,
    attention_config,
    tp_size: int,
    outcome,
) -> None:
    """vLLM's experts factory is restored after the Attention model, also when
    vLLM's constructor raised.

    Why: models built later in the process need vLLM's experts.
    """
    _set_tp_size(monkeypatch, tp_size)

    with outcome:
        adapter.AFDQwen3MoeForCausalLM(vllm_config=attention_config)

    assert adapter.native.FusedMoEFactory is fused_moe.FusedMoEFactory


def test_attention_refuses_a_replaced_experts_factory(
    monkeypatch: pytest.MonkeyPatch,
    attention_config,
) -> None:
    """Attention refuses to swap qwen3_moe.FusedMoEFactory once it is not vLLM's.

    Why: a nested swap, or someone else's, would stack with this one.
    """
    monkeypatch.setattr(adapter.native, "FusedMoEFactory", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="already replaced"):
        adapter.AFDQwen3MoeForCausalLM(vllm_config=attention_config)


def test_routed_experts_shell_builds_only_native_moe_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vllm_config = _model_config(layer_count=2)
    vllm_config.additional_config = {
        "afd": {
            "role": "ffn",
            "connector": DEEPEP_M2N_CONNECTOR,
            "compute_gate_on_attention": True,
        }
    }
    calls: dict[str, list[str]] = {"moe": []}
    built_blocks: list[nn.Module] = []

    def make_moe(*args, **kwargs):
        block = _stage_type("moe")(calls, *args, **kwargs)
        block.experts = SimpleNamespace(routed_experts=object())
        built_blocks.append(block)
        return block

    monkeypatch.setattr(adapter, "current_platform", _platform(is_cuda=True))
    monkeypatch.setattr(adapter.native, "Qwen3MoeSparseMoeBlock", make_moe)

    model = adapter.AFDQwen3MoeRoutedExperts(
        vllm_config=vllm_config,
        prefix="draft",
    )

    assert calls["moe"] == [
        "draft.model.layers.0.mlp",
        "draft.model.layers.1.mlp",
    ]
    assert set(dict(model.named_parameters())) == {
        "model.layers.0.mlp.weight",
        "model.layers.1.mlp.weight",
    }
    assert model.get_experts_layer_indices() == (0, 1)
    assert model.get_routed_experts(0) is built_blocks[0].experts.routed_experts
    assert model.get_routed_experts(1) is built_blocks[1].experts.routed_experts
    assert not model.is_unused_checkpoint_weight("model.layers.0.mlp.gate.weight")
    assert not model.is_unused_checkpoint_weight(
        "model.layers.0.mlp.experts.0.gate_proj.weight"
    )
    assert model.is_unused_checkpoint_weight("lm_head.weight")
    assert model.is_unused_checkpoint_weight(
        "model.layers.0.mlp.shared_expert.gate_proj.weight"
    )
    assert model.is_unused_checkpoint_weight("model.layers.0.self_attn.q_proj.weight")
    assert model.is_unused_checkpoint_weight(
        "mtp.layers.0.mlp.experts.0.gate_proj.weight"
    )


@pytest.mark.parametrize(
    "schedule", [{"mlp_only_layers": [3]}, {"decoder_sparse_step": 2}]
)
def test_dense_layers_fail_closed(monkeypatch: pytest.MonkeyPatch, schedule) -> None:
    """Every layer must be MoE.

    Why: the routed FFN runner serves MoE layers only, so a dense layer's MLP
    would run on neither role.
    """
    monkeypatch.setattr(adapter, "current_platform", _platform(is_cuda=True))

    with pytest.raises(RuntimeError, match="every layer to be MoE"):
        adapter._validate_supported_config(
            _model_config(layer_count=4, **schedule), AFDConfig()
        )


def test_shared_experts_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Qwen3 checkpoint with shared experts is rejected.

    Why: neither the Attention proxy nor the routed FFN runner computes a
    shared expert, so its output would be dropped without an error.
    """
    monkeypatch.setattr(adapter, "current_platform", _platform(is_cuda=True))
    vllm_config = _model_config()
    vllm_config.model_config.hf_text_config.shared_expert_intermediate_size = 64

    with pytest.raises(RuntimeError, match="does not support shared experts"):
        adapter._validate_supported_config(vllm_config, AFDConfig())


def test_rocm_platform_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        adapter,
        "current_platform",
        _platform(is_cuda=False, device_type="cuda"),
    )

    with pytest.raises(RuntimeError, match="CUDA only"):
        adapter._validate_supported_config(_model_config(), AFDConfig())


@pytest.mark.parametrize(
    ("config_name", "message"),
    [
        ("speculative_config", "speculative decoding"),
        ("lora_config", "LoRA"),
    ],
)
def test_unsupported_model_features_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    config_name: str,
    message: str,
) -> None:
    vllm_config = _model_config()
    setattr(vllm_config, config_name, SimpleNamespace())
    monkeypatch.setattr(
        adapter,
        "current_platform",
        _platform(is_cuda=True),
    )

    with pytest.raises(RuntimeError, match=message):
        adapter._validate_supported_config(vllm_config, AFDConfig())
