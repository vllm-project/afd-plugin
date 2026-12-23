# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Qwen3.5/3.6 over DeepEP M2N: the experts-only FFN model."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from torch import nn  # noqa: E402
from transformers import Qwen3_5MoeTextConfig  # noqa: E402
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)

from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import qwen3_5 as adapter  # noqa: E402
from tests.unit.fakes.platform import use_cpu_moe_factory  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

# Qwen/Qwen3.6-35B-A3B's layer schedule and experts, at a toy width.
NUM_LAYERS = 40
NUM_EXPERTS = 256
TOP_K = 8
HIDDEN_SIZE = 16
MOE_INTERMEDIATE_SIZE = 8
LINEAR_LAYER = "model.language_model.layers.0"
FULL_LAYER = "model.language_model.layers.3"
VISION_BLOCK = "model.visual.blocks.0"
MTP_LAYER = "mtp.layers.0"

# One tensor of each of the 67 name patterns of Qwen/Qwen3.6-35B-A3B
# (revision 345d467b, 1045 tensors), by the role that loads it.
CHECKPOINT_PATTERNS: dict[str | None, tuple[str, ...]] = {
    "attention": (
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        *(
            f"{LINEAR_LAYER}.linear_attn.{name}"
            for name in (
                "A_log",
                "conv1d.weight",
                "dt_bias",
                "in_proj_a.weight",
                "in_proj_b.weight",
                "in_proj_qkv.weight",
                "in_proj_z.weight",
                "norm.weight",
                "out_proj.weight",
            )
        ),
        *(
            f"{FULL_LAYER}.{name}"
            for name in (
                "input_layernorm.weight",
                "mlp.gate.weight",
                "mlp.shared_expert.down_proj.weight",
                "mlp.shared_expert.gate_proj.weight",
                "mlp.shared_expert.up_proj.weight",
                "mlp.shared_expert_gate.weight",
                "post_attention_layernorm.weight",
                "self_attn.k_norm.weight",
                "self_attn.k_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.q_proj.weight",
                "self_attn.v_proj.weight",
            )
        ),
    ),
    "ffn": (
        f"{FULL_LAYER}.mlp.experts.down_proj",
        f"{FULL_LAYER}.mlp.experts.gate_up_proj",
    ),
    # The vision tower and the MTP drafter, which neither role loads.
    None: (
        *(
            f"{VISION_BLOCK}.{name}"
            for name in (
                "attn.proj.bias",
                "attn.proj.weight",
                "attn.qkv.bias",
                "attn.qkv.weight",
                "mlp.linear_fc1.bias",
                "mlp.linear_fc1.weight",
                "mlp.linear_fc2.bias",
                "mlp.linear_fc2.weight",
                "norm1.bias",
                "norm1.weight",
                "norm2.bias",
                "norm2.weight",
            )
        ),
        *(
            f"model.visual.{name}"
            for name in (
                "merger.linear_fc1.bias",
                "merger.linear_fc1.weight",
                "merger.linear_fc2.bias",
                "merger.linear_fc2.weight",
                "merger.norm.bias",
                "merger.norm.weight",
                "patch_embed.proj.bias",
                "patch_embed.proj.weight",
                "pos_embed.weight",
            )
        ),
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        *(
            f"{MTP_LAYER}.{name}"
            for name in (
                "input_layernorm.weight",
                "mlp.experts.down_proj",
                "mlp.experts.gate_up_proj",
                "mlp.gate.weight",
                "mlp.shared_expert.down_proj.weight",
                "mlp.shared_expert.gate_proj.weight",
                "mlp.shared_expert.up_proj.weight",
                "mlp.shared_expert_gate.weight",
                "post_attention_layernorm.weight",
                "self_attn.k_norm.weight",
                "self_attn.k_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.q_proj.weight",
                "self_attn.v_proj.weight",
            )
        ),
    ),
}
EXPERT_PATHS = (
    "experts.routed_experts.w13_weight",
    "experts.routed_experts.w2_weight",
)


def _text_config() -> Qwen3_5MoeTextConfig:
    return Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=MOE_INTERMEDIATE_SIZE,
        shared_expert_intermediate_size=MOE_INTERMEDIATE_SIZE,
    )


def _m2n_config(role: str):
    text_config = _text_config()
    config = attention_moe_vllm_config(
        connector=DEEPEP_M2N_CONNECTOR,
        compute_gate_on_attention=True,
        hf_text_config=text_config,
        multimodal_config=SimpleNamespace(language_model_only=True),
    )
    config.additional_config["afd"]["role"] = role
    return config


def _build(model_cls: type[nn.Module], config, **kwargs) -> nn.Module:
    with set_current_vllm_config(config):
        return model_cls(vllm_config=config, **kwargs)


class _StandInLayer(nn.Module):
    """vLLM's gate and shared-expert layers, which need tensor-parallel state."""

    def __init__(self, *_args, **_kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))


@pytest.fixture
def cpu_m2n(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build vLLM's Qwen3.5/3.6 MoE modules on CPU as one CUDA DeepEP M2N rank."""
    use_cpu_moe_factory(monkeypatch)
    single_rank = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    for group in ("_TP", "_PP", "_DP", "_PCP", "_EP"):
        monkeypatch.setattr(parallel_state, group, single_rank)
    monkeypatch.setattr(remote, "current_platform", SimpleNamespace(device_type="cuda"))
    monkeypatch.setattr(
        adapter, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    # The shell builds its experts through the adapter's own fused_moe name;
    # use_cpu_moe_factory redirects only remote's past an Ascend patch.
    monkeypatch.setattr(adapter, "fused_moe", remote.fused_moe)


def test_real_checkpoint_tensors_split_between_the_roles():
    """Over every tensor-name pattern of the real checkpoint, Attention keeps
    each text tensor but the routed experts, the FFN only the routed experts,
    and neither the vision tower or the MTP drafter.

    Why: a tensor both roles load wastes memory, and one neither loads leaves
    a parameter unset.
    """
    attention = partial(adapter._checkpoint_weight_roles, routes_on_attention=True)
    ffn = adapter.AFDQwen3_5MoeRoutedExperts.experts_spec.is_routed_expert_weight
    roles = {(True, False): "attention", (False, True): "ffn", (False, False): None}

    owners = {
        name: roles.get(("attention" in attention(name), ffn(name)), "both")
        for names in CHECKPOINT_PATTERNS.values()
        for name in names
    }

    assert len(owners) == 67
    assert owners == {
        name: owner for owner, names in CHECKPOINT_PATTERNS.items() for name in names
    }


@pytest.mark.parametrize(
    "language_model",
    ["model.language_model.", "language_model.model."],
    ids=["checkpoint-names", "vllm-names"],
)
def test_ffn_shell_builds_and_loads_only_the_routed_experts(cpu_m2n, language_model):
    """The FFN role builds only vLLM's routed experts, at their native paths,
    and loads the checkpoint's fused expert tensors into them unchanged, under
    the checkpoint's names or vLLM's own.

    Why: Attention runs the gate and the gated shared expert; the FFN runs the
    routes it receives with vLLM's experts kernel, and the checkpoint's
    [gate; up] layout is already vLLM's. vLLM's missing-weight check skips
    unquantized experts, so dropping a name layout would leave them unset with
    no error.
    """
    shell = _build(adapter.AFDQwen3_5MoeRoutedExperts, _m2n_config("ffn"))
    gate_up = torch.randn(NUM_EXPERTS, 2 * MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE)
    down = torch.randn(NUM_EXPERTS, HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE)
    experts = {
        f"{FULL_LAYER}.mlp.experts.gate_up_proj": gate_up,
        f"{FULL_LAYER}.mlp.experts.down_proj": down,
    }

    # Every other checkpoint tensor is dropped before loading, whatever its
    # shape.
    loaded = shell.load_weights(
        (
            name.replace("model.language_model.", language_model, 1),
            experts.get(name, torch.randn(1)),
        )
        for names in CHECKPOINT_PATTERNS.values()
        for name in names
    )

    assert {name for name, _ in shell.named_parameters()} == {
        f"model.layers.{layer_idx}.mlp.{path}"
        for layer_idx in range(NUM_LAYERS)
        for path in EXPERT_PATHS
    }
    assert loaded == {f"model.layers.3.mlp.{path}" for path in EXPERT_PATHS}
    routed_experts = shell.get_routed_experts(3)
    assert torch.equal(routed_experts.w13_weight, gate_up)
    assert torch.equal(routed_experts.w2_weight, down)
    assert routed_experts.activation == MoEActivation.SILU
    assert shell.get_experts_layer_indices() == tuple(range(NUM_LAYERS))


def test_ffn_shell_experts_match_the_role_aware_ffn_block(cpu_m2n, monkeypatch):
    """Each layer's routed experts have the parameter names, shapes and dtypes
    of the experts in the role-aware model's FFN block.

    Why: the routed runner and the DeepEP M2N kernels read these tensors; the
    shell only leaves out the gate and the shared expert around them.
    """
    monkeypatch.setattr(
        adapter.next_native,
        "get_ep_group",
        lambda: SimpleNamespace(device_group=SimpleNamespace(size=lambda: 1)),
    )
    monkeypatch.setattr(
        adapter.next_native, "get_tensor_model_parallel_world_size", lambda: 1
    )
    for name in ("GateLinear", "ReplicatedLinear", "Qwen3NextMLP"):
        monkeypatch.setattr(adapter.next_native, name, _StandInLayer)
    shell = _build(adapter.AFDQwen3_5MoeRoutedExperts, _m2n_config("ffn"))
    # Its own config: vLLM registers each MoE layer once per config.
    config = _m2n_config("ffn")
    with set_current_vllm_config(config):
        role_aware = adapter.AFDQwen3_5DecoderLayer(
            config,
            layer_type="full_attention",
            prefix="language_model.model.layers.3",
        )

    def experts_params(experts: nn.Module) -> set[tuple[str, tuple[int, ...], object]]:
        return {
            (name, tuple(param.shape), param.dtype)
            for name, param in experts.named_parameters()
        }

    assert experts_params(shell.get_routed_experts(3)) == experts_params(
        role_aware.mlp.experts.routed_experts
    )


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("platform.is_cuda", lambda: False, "CUDA execution only"),
        ("afd.connector", "P2pNcclAFDConnector", "requires DeepEPM2NAFDConnector"),
        (
            "vllm.model_config.hf_text_config.model_type",
            "qwen3_5_text",
            "requires qwen3_5_moe_text",
        ),
        ("vllm.speculative_config", SimpleNamespace(), "speculative decoding"),
        ("vllm.lora_config", SimpleNamespace(), "LoRA"),
    ],
    ids=["not-cuda", "p2p", "dense-checkpoint", "speculative", "lora"],
)
def test_unsupported_modes_fail_closed(
    monkeypatch: pytest.MonkeyPatch, setting, value, message
):
    """Why: the experts-only FFN serves only Attention-side routing on CUDA,
    which DeepEP M2N gives; P2P sends no routes, and a dense checkpoint has no
    experts."""
    scope = SimpleNamespace(
        platform=SimpleNamespace(is_cuda=lambda: True),
        afd=SimpleNamespace(
            connector=DEEPEP_M2N_CONNECTOR, compute_gate_on_attention=True
        ),
        vllm=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    model_type="qwen3_5_moe_text", shared_expert_intermediate_size=16
                )
            ),
            speculative_config=None,
            lora_config=None,
        ),
    )
    *parents, field = setting.split(".")
    target = scope
    for parent in parents:
        target = getattr(target, parent)
    setattr(target, field, value)
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    with pytest.raises(RuntimeError, match=message):
        adapter._validate_routed_experts_config(scope.vllm, scope.afd)


@pytest.mark.parametrize(
    ("config_field", "setting", "value", "message"),
    [
        (
            "multimodal_config",
            "language_model_only",
            False,
            "pass --language-model-only",
        ),
        (
            "hf_text_config",
            "shared_expert_intermediate_size",
            0,
            "requires a shared expert",
        ),
    ],
    ids=["not-text-only", "no-shared-expert"],
)
def test_ffn_shell_rejects_what_attention_rejects_before_building_experts(
    cpu_m2n, monkeypatch, config_field, setting, value, message
):
    """The FFN shell refuses the configurations Attention's model refuses, before
    it builds any experts.

    Why: an FFN that started alone would load its experts and wait for an
    Attention peer that never joins.
    """
    config = _m2n_config("ffn")
    setattr(getattr(config.model_config, config_field), setting, value)
    monkeypatch.setattr(
        adapter.fused_moe,
        "FusedMoEFactory",
        lambda **_kwargs: pytest.fail("experts were built"),
    )

    with pytest.raises(RuntimeError, match=message):
        _build(adapter.AFDQwen3_5MoeRoutedExperts, config)
