# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Qwen3.5/3.6 over DeepEP M2N: the experts-only FFN model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from transformers import Qwen3_5MoeTextConfig  # noqa: E402
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402

from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import qwen3_5 as adapter  # noqa: E402
from tests.unit.fakes.platform import use_cpu_moe_factory  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

NUM_LAYERS = 4
NUM_EXPERTS = 8
HIDDEN_SIZE = 16
MOE_INTERMEDIATE_SIZE = 8


@pytest.fixture
def ffn_config(monkeypatch: pytest.MonkeyPatch):
    """The config of one DeepEP M2N FFN rank, with vLLM's experts on CPU."""
    use_cpu_moe_factory(monkeypatch)
    monkeypatch.setattr(adapter, "fused_moe", remote.fused_moe)
    rank = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    for group in ("_TP", "_PP", "_DP", "_PCP", "_EP"):
        monkeypatch.setattr(parallel_state, group, rank)
    config = attention_moe_vllm_config(
        connector=DEEPEP_M2N_CONNECTOR,
        compute_gate_on_attention=True,
        hf_text_config=Qwen3_5MoeTextConfig(
            hidden_size=HIDDEN_SIZE,
            num_hidden_layers=NUM_LAYERS,
            num_experts=NUM_EXPERTS,
            num_experts_per_tok=2,
            moe_intermediate_size=MOE_INTERMEDIATE_SIZE,
            shared_expert_intermediate_size=MOE_INTERMEDIATE_SIZE,
        ),
        multimodal_config=SimpleNamespace(language_model_only=True),
    )
    config.additional_config["afd"]["role"] = "ffn"
    return config


def _build_shell(config) -> adapter.AFDQwen3_5MoeRoutedExperts:
    with set_current_vllm_config(config):
        return adapter.AFDQwen3_5MoeRoutedExperts(vllm_config=config)


@pytest.mark.parametrize(
    "prefix",
    ["model.language_model.", "language_model.model."],
    ids=["checkpoint-names", "vllm-names"],
)
def test_ffn_shell_builds_and_loads_only_the_routed_experts(ffn_config, prefix):
    """The FFN holds only vLLM's routed experts and loads the checkpoint's fused
    expert tensors into them, under either name vLLM's own loader takes.

    Why: Attention runs the gate and the shared expert. vLLM's missing-weight
    check skips unquantized experts, so a dropped name would leave them unset
    with no error.
    """
    gate_up = torch.randn(NUM_EXPERTS, 2 * MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE)
    down = torch.randn(NUM_EXPERTS, HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE)
    unused = (
        f"{prefix}embed_tokens.weight",
        f"{prefix}layers.3.mlp.gate.weight",
        f"{prefix}layers.3.mlp.shared_expert.up_proj.weight",
        f"{prefix}layers.3.mlp.shared_expert_gate.weight",
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        "mtp.layers.0.mlp.experts.gate_up_proj",
    )
    shell = _build_shell(ffn_config)

    loaded = shell.load_weights(
        [
            (f"{prefix}layers.3.mlp.experts.gate_up_proj", gate_up),
            (f"{prefix}layers.3.mlp.experts.down_proj", down),
            *((name, torch.randn(1)) for name in unused),
        ]
    )

    experts = [
        f"model.layers.{layer}.mlp.experts.routed_experts.{weight}"
        for layer in range(NUM_LAYERS)
        for weight in ("w13_weight", "w2_weight")
    ]
    assert [name for name, _ in shell.named_parameters()] == experts
    assert loaded == set(experts[-2:])
    # vLLM pads each half of w13, and w2, for some kernels (Blackwell: to 128).
    routed_experts = shell.get_routed_experts(3)
    gate, up = routed_experts.w13_weight.chunk(2, dim=1)
    size = MOE_INTERMEDIATE_SIZE
    assert torch.equal(gate[:, :size], gate_up[:, :size])
    assert torch.equal(up[:, :size], gate_up[:, size:])
    assert torch.equal(routed_experts.w2_weight[..., :size], down)


@pytest.mark.parametrize(
    ("config_field", "setting", "value", "message"),
    [
        ("multimodal_config", "language_model_only", False, "--language-model-only"),
        ("hf_text_config", "shared_expert_intermediate_size", 0, "shared expert"),
    ],
    ids=["not-text-only", "no-shared-expert"],
)
def test_ffn_shell_rejects_what_attention_rejects_before_building_experts(
    ffn_config, monkeypatch, config_field, setting, value, message
):
    """Why: an FFN that started alone would load its experts and wait for an
    Attention peer that never joins."""
    setattr(getattr(ffn_config.model_config, config_field), setting, value)
    monkeypatch.setattr(
        adapter.fused_moe,
        "FusedMoEFactory",
        lambda **_kwargs: pytest.fail("experts were built"),
    )

    with pytest.raises(RuntimeError, match=message):
        _build_shell(ffn_config)
