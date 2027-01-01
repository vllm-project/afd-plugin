# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

from __future__ import annotations

from contextlib import nullcontext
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
from vllm.config import CompilationMode, set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers import fused_moe  # noqa: E402

from afd_plugin.config import DEEPEP_M2N_CONNECTOR, AFDConfig  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import qwen3_moe as adapter  # noqa: E402
from tests.unit.fakes.model_layers import stage_type as _stage_type  # noqa: E402
from tests.unit.fakes.platform import use_cpu_moe_factory  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

NATIVE_MOE_BLOCK = adapter.native.Qwen3MoeSparseMoeBlock


@pytest.fixture
def construction_env(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, list[str]] = {
        "attention": [],
        "gate": [],
        "moe": [],
        "norm": [],
    }

    def bind(stage_type):
        return lambda *args, **kwargs: stage_type(calls, *args, **kwargs)

    monkeypatch.setattr(
        adapter.native,
        "Qwen3MoeAttention",
        bind(_stage_type("attention")),
    )
    monkeypatch.setattr(
        adapter.native,
        "Qwen3MoeSparseMoeBlock",
        bind(_stage_type("moe")),
    )
    monkeypatch.setattr(adapter.native, "RMSNorm", bind(_stage_type("norm")))
    monkeypatch.setattr(
        adapter.native,
        "GateLinear",
        bind(_stage_type("gate")),
    )
    single_rank = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    monkeypatch.setattr(parallel_state, "_PP", single_rank)
    return calls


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


def _single_ep_rank() -> SimpleNamespace:
    return SimpleNamespace(device_group=SimpleNamespace(size=lambda: 1))


@pytest.fixture
def attention_moe_env(monkeypatch: pytest.MonkeyPatch):
    """A real vLLM config and CUDA placement for the Attention MoE runners."""
    use_cpu_moe_factory(monkeypatch)
    model_config = _model_config(layer_count=2).model_config
    config = attention_moe_vllm_config(**vars(model_config))
    monkeypatch.setattr(remote, "current_platform", _platform(is_cuda=True))
    monkeypatch.setattr(adapter.native, "get_ep_group", _single_ep_rank)
    monkeypatch.setattr(
        adapter.native, "get_tensor_model_parallel_world_size", lambda: 1
    )
    with set_current_vllm_config(config):
        yield config


@pytest.fixture
def cuda_construction_env(
    monkeypatch: pytest.MonkeyPatch, construction_env, attention_moe_env
):
    """Stand-in native stages, except vLLM's MoE block with real runners."""
    monkeypatch.setattr(adapter.native, "Qwen3MoeSparseMoeBlock", NATIVE_MOE_BLOCK)
    return attention_moe_env


def _make_layer(vllm_config) -> adapter.AFDQwen3MoeDecoderLayer:
    return adapter.AFDQwen3MoeDecoderLayer(vllm_config, "model.layers.5")


def test_attention_moe_block_owns_only_the_native_gate(cuda_construction_env) -> None:
    """vLLM's MoE block owns only the native gate, at mlp.gate.weight.

    Why: Attention routes with the checkpoint's gate; FFN owns every expert.
    """
    layer = _make_layer(cuda_construction_env)

    assert isinstance(layer.mlp, NATIVE_MOE_BLOCK)
    assert set(dict(layer.named_parameters())) == {
        "self_attn.weight",
        "mlp.gate.weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
    }
    assert list(layer.mlp.experts.buffers()) == []


@pytest.mark.parametrize(
    ("tp_size", "sequence_parallel"), [(1, False), (2, True)], ids=["tp1", "tp2"]
)
def test_attention_tp_ranks_send_their_own_slice(
    monkeypatch: pytest.MonkeyPatch,
    cuda_construction_env,
    tp_size: int,
    sequence_parallel: bool,
) -> None:
    """At Attention TP > 1 the MoE block is sequence-parallel.

    Why: TP peers hold the same tokens, so each must send a disjoint slice.
    """
    monkeypatch.setattr(
        adapter.native, "get_tensor_model_parallel_world_size", lambda: tp_size
    )

    layer = _make_layer(cuda_construction_env)

    assert layer.mlp.is_sequence_parallel is sequence_parallel


@pytest.mark.parametrize(
    ("tp_size", "outcome"),
    [
        (1, nullcontext()),
        (16, pytest.raises(ValueError, match="greater than the number of experts")),
    ],
    ids=["built", "native-error"],
)
def test_attention_moe_restores_vllm_experts_factory(
    monkeypatch: pytest.MonkeyPatch,
    cuda_construction_env,
    tp_size: int,
    outcome,
) -> None:
    """vLLM's experts factory is restored after the Attention MoE block,
    also when its constructor raised.

    Why: models built later in the process need vLLM's experts.
    """
    monkeypatch.setattr(
        adapter.native, "get_tensor_model_parallel_world_size", lambda: tp_size
    )

    with outcome:
        _make_layer(cuda_construction_env)

    assert adapter.native.FusedMoEFactory is fused_moe.FusedMoEFactory


def test_attention_moe_refuses_a_replaced_experts_factory(
    monkeypatch: pytest.MonkeyPatch,
    cuda_construction_env,
) -> None:
    """Attention refuses to swap qwen3_moe.FusedMoEFactory once it is not vLLM's.

    Why: a nested swap, or someone else's, would stack with this one.
    """
    monkeypatch.setattr(adapter.native, "FusedMoEFactory", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="already replaced"):
        _make_layer(cuda_construction_env)


def test_model_builds_its_layers_with_remote_experts(
    monkeypatch: pytest.MonkeyPatch,
    cuda_construction_env,
) -> None:
    """Every MoE layer of the Attention model has its gate and no expert weights.

    Why: the FFN owns the experts; native layers would load them here too.
    """
    cuda_construction_env.compilation_config.mode = CompilationMode.NONE
    monkeypatch.setattr(adapter, "current_platform", _platform(is_cuda=True))
    monkeypatch.setattr(adapter.native, "VocabParallelEmbedding", nn.Identity)

    model = adapter.AFDQwen3MoeModel(vllm_config=cuda_construction_env)

    assert model.get_experts_layer_indices() == (0, 1)
    assert {name for name, _ in model.named_parameters() if ".mlp." in name} == {
        "layers.0.mlp.gate.weight",
        "layers.1.mlp.gate.weight",
    }


def test_routed_experts_shell_builds_only_native_moe_blocks(
    monkeypatch: pytest.MonkeyPatch,
    construction_env,
) -> None:
    vllm_config = _model_config(layer_count=2)
    vllm_config.additional_config = {
        "afd": {
            "role": "ffn",
            "connector": DEEPEP_M2N_CONNECTOR,
            "compute_gate_on_attention": True,
        }
    }
    built_blocks: list[nn.Module] = []
    base_moe = adapter.native.Qwen3MoeSparseMoeBlock

    def make_moe(*args, **kwargs):
        block = base_moe(*args, **kwargs)
        block.experts = SimpleNamespace(routed_experts=object())
        built_blocks.append(block)
        return block

    monkeypatch.setattr(adapter, "current_platform", _platform(is_cuda=True))
    monkeypatch.setattr(adapter.native, "Qwen3MoeSparseMoeBlock", make_moe)

    model = adapter.AFDQwen3MoeRoutedExperts(
        vllm_config=vllm_config,
        prefix="draft",
    )

    assert construction_env["moe"] == [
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


def test_attention_causal_lm_reports_its_remote_moe_blocks_as_native(
    monkeypatch: pytest.MonkeyPatch,
    cuda_construction_env,
) -> None:
    """The Attention causal LM reports its MoE blocks through native metadata.

    Why: the native constructor raises if it finds no native MoE block.
    """
    layer = _make_layer(cuda_construction_env)

    class FakeAFDModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList((layer,))
            self.embed_tokens = nn.Embedding(128, 16)
            self.make_empty_intermediate_tensors = lambda *args, **kwargs: None

    class FakeLMHead(nn.Module):
        def __init__(self, vocab_size, hidden_size, **kwargs) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))

    monkeypatch.setattr(
        adapter,
        "AFDQwen3MoeModel",
        lambda **_kwargs: FakeAFDModel(),
    )
    monkeypatch.setattr(adapter.native, "ParallelLMHead", FakeLMHead)
    monkeypatch.setattr(adapter.native, "LogitsProcessor", lambda *_args: object())

    model = adapter.AFDQwen3MoeForCausalLM(vllm_config=cuda_construction_env)

    assert model.moe_layers == [layer.mlp.experts]
    assert model.num_moe_layers == 1
    assert model.num_logical_experts == 8
    assert model.num_local_physical_experts == 8


def test_dense_layers_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every layer must be MoE.

    Why: the routed FFN runner serves MoE layers only, so a dense layer's MLP
    would run on neither role.
    """
    monkeypatch.setattr(adapter, "current_platform", _platform(is_cuda=True))

    with pytest.raises(RuntimeError, match="every layer to be MoE"):
        adapter._validate_supported_config(
            _model_config(layer_count=4, mlp_only_layers=[3]), AFDConfig()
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
