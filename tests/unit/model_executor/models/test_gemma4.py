# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Gemma 4 over DeepEP M2N: role-local construction, weights and scope."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from torch import nn  # noqa: E402
from transformers import Gemma4TextConfig  # noqa: E402
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers import fused_moe  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum  # noqa: E402

from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import gemma4 as adapter  # noqa: E402
from tests.unit.fakes.platform import use_cpu_moe_factory  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

# google/gemma-4-26B-A4B-it's layer schedule and experts, at a toy width.
NUM_LAYERS = 30
NUM_EXPERTS = 128
TOP_K = 8
HIDDEN_SIZE = 16
MOE_INTERMEDIATE_SIZE = 8
CHECKPOINT_LAYER = "model.language_model.layers.3"
VISION_LAYER = "model.vision_tower.encoder.layers.0"

# One tensor of each of the 42 name patterns of google/gemma-4-26B-A4B-it
# (revision 4d7ae498, 1013 tensors), by the role that loads it.
CHECKPOINT_PATTERNS: dict[str | None, tuple[str, ...]] = {
    "attention": (
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        *(
            f"{CHECKPOINT_LAYER}.{name}"
            for name in (
                "input_layernorm.weight",
                "layer_scalar",
                "mlp.down_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "post_attention_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "post_feedforward_layernorm_1.weight",
                "post_feedforward_layernorm_2.weight",
                "pre_feedforward_layernorm.weight",
                "pre_feedforward_layernorm_2.weight",
                "router.per_expert_scale",
                "router.proj.weight",
                "router.scale",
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
        f"{CHECKPOINT_LAYER}.experts.down_proj",
        f"{CHECKPOINT_LAYER}.experts.gate_up_proj",
    ),
    # The vision tower, which vLLM's text model drops.
    None: (
        "model.embed_vision.embedding_projection.weight",
        "model.vision_tower.patch_embedder.input_proj.weight",
        "model.vision_tower.patch_embedder.position_embedding_table",
        "model.vision_tower.std_bias",
        "model.vision_tower.std_scale",
        *(
            f"{VISION_LAYER}.{name}"
            for name in (
                "input_layernorm.weight",
                "mlp.down_proj.linear.weight",
                "mlp.gate_proj.linear.weight",
                "mlp.up_proj.linear.weight",
                "post_attention_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "self_attn.k_norm.weight",
                "self_attn.k_proj.linear.weight",
                "self_attn.o_proj.linear.weight",
                "self_attn.q_norm.weight",
                "self_attn.q_proj.linear.weight",
                "self_attn.v_proj.linear.weight",
            )
        ),
    ),
}


def _text_config() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        vocab_size=64,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=32,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        hidden_size_per_layer_input=0,
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=NUM_EXPERTS,
        top_k_experts=TOP_K,
        moe_intermediate_size=MOE_INTERMEDIATE_SIZE,
    )


def _m2n_config(role: str):
    text_config = _text_config()
    config = attention_moe_vllm_config(
        connector=DEEPEP_M2N_CONNECTOR,
        compute_gate_on_attention=True,
        hf_config=text_config,
        hf_text_config=text_config,
        head_dtype=torch.float32,
    )
    config.additional_config["afd"]["role"] = role
    if role == "attention":
        # As the recipes pass it; the FFN role runs no attention and needs none.
        config.attention_config.backend = AttentionBackendEnum.TRITON_ATTN
    return config


def _build(model_cls: type[nn.Module], config) -> nn.Module:
    with set_current_vllm_config(config):
        return model_cls(vllm_config=config)


class _Attention(nn.Module):
    """Stands in for Gemma4Attention, whose attention backend needs a GPU."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1))


@pytest.fixture
def cpu_m2n(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build vLLM's Gemma 4 modules on CPU as one CUDA DeepEP M2N rank."""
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
    monkeypatch.setattr(adapter.native, "Gemma4Attention", _Attention)


def test_attention_builds_vllm_gemma4_with_weightless_remote_experts(cpu_m2n):
    """Attention builds vLLM's Gemma 4 text model; only the experts are
    remote: they hold no parameters and register like native MoE layers.

    Why: the FFN role owns every expert, while the router, the dense MLP and
    the norms run on Attention exactly as in vLLM.
    """
    config = _m2n_config("attention")

    model = _build(adapter.AFDGemma4ForCausalLM, config)

    names = [name for name, _ in model.named_parameters()]
    assert {
        name.removeprefix("model.layers.0.")
        for name in names
        if name.startswith("model.layers.0.")
    } == {
        "self_attn.weight",
        "mlp.gate_up_proj.weight",
        "mlp.down_proj.weight",
        "router.proj.weight",
        "router.scale",
        "router.per_expert_scale",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "post_feedforward_layernorm_1.weight",
        "pre_feedforward_layernorm_2.weight",
        "post_feedforward_layernorm_2.weight",
    }
    assert not any(".experts." in name for name in names)
    assert config.compilation_config.static_all_moe_layers == [
        f"model.layers.{layer_idx}.experts" for layer_idx in range(NUM_LAYERS)
    ]
    assert model.get_experts_layer_indices() == tuple(range(NUM_LAYERS))
    assert (model.num_moe_layers, model.num_logical_experts) == (
        NUM_LAYERS,
        NUM_EXPERTS,
    )
    assert adapter.native.FusedMoEFactory is fused_moe.FusedMoEFactory


def test_attention_loads_every_checkpoint_tensor_but_the_experts(cpu_m2n):
    """Attention drops the expert tensors and loads the rest with vLLM's
    loader, which also drops the vision tower.

    Why: the remote experts own no parameters, so an expert tensor that
    reached them would fail the load.
    """
    model = _build(adapter.AFDGemma4ForCausalLM, _m2n_config("attention"))
    router = torch.randn(NUM_EXPERTS, HIDDEN_SIZE)
    norm = torch.randn(HIDDEN_SIZE)
    weights = [
        (f"{CHECKPOINT_LAYER}.experts.gate_up_proj", torch.randn(NUM_EXPERTS, 2, 2)),
        (f"{CHECKPOINT_LAYER}.experts.down_proj", torch.randn(NUM_EXPERTS, 2, 2)),
        (f"{CHECKPOINT_LAYER}.router.proj.weight", router),
        (f"{CHECKPOINT_LAYER}.pre_feedforward_layernorm_2.weight", norm),
        ("model.vision_tower.encoder.layers.3.mlp.fc1.weight", torch.randn(1)),
    ]

    loaded = model.load_weights(weights)

    assert loaded == {
        "model.layers.3.router.proj.weight",
        "model.layers.3.pre_feedforward_layernorm_2.weight",
    }
    layer = model.model.layers[3]
    assert torch.equal(layer.router.proj.weight, router)
    assert torch.equal(layer.pre_feedforward_layernorm_2.weight, norm)


def test_real_checkpoint_tensors_split_between_the_roles():
    """Over every tensor-name pattern of the real checkpoint, Attention keeps
    each text tensor but the experts, the FFN only the experts, and neither
    the vision tower.

    Why: a tensor both roles load wastes memory, and one neither loads leaves
    a parameter unset.
    """
    attention = adapter.AFDGemma4ForCausalLM.hf_to_vllm_mapper
    ffn = adapter.AFDGemma4RoutedExperts.experts_spec.is_routed_expert_weight
    roles = {(True, False): "attention", (False, True): "ffn", (False, False): None}

    owners = {
        name: roles.get((attention.map_name(name) is not None, ffn(name)), "both")
        for names in CHECKPOINT_PATTERNS.values()
        for name in names
    }

    assert owners == {
        name: owner for owner, names in CHECKPOINT_PATTERNS.items() for name in names
    }


def test_attention_restores_vllm_experts_factory_when_construction_fails(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Why: models built later in the process need vLLM's experts."""

    def failing_attention(*args, **kwargs):
        raise RuntimeError("attention construction failed")

    monkeypatch.setattr(adapter.native, "Gemma4Attention", failing_attention)

    with pytest.raises(RuntimeError, match="attention construction failed"):
        _build(adapter.AFDGemma4ForCausalLM, _m2n_config("attention"))

    assert adapter.native.FusedMoEFactory is fused_moe.FusedMoEFactory


def test_attention_refuses_a_replaced_experts_factory(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Why: a nested swap, or someone else's, would stack with this one."""
    monkeypatch.setattr(adapter.native, "FusedMoEFactory", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="already replaced"):
        _build(adapter.AFDGemma4ForCausalLM, _m2n_config("attention"))


def test_ffn_shell_builds_and_loads_only_the_experts(cpu_m2n):
    """The FFN role builds only vLLM's gelu_tanh experts, at their native
    paths, and loads the checkpoint's fused expert tensors into them.

    Why: Attention owns everything else; the FFN runs the routes it receives
    with vLLM's experts kernel and the model's activation.
    """
    shell = _build(adapter.AFDGemma4RoutedExperts, _m2n_config("ffn"))
    gate_up = torch.randn(NUM_EXPERTS, 2 * MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE)
    down = torch.randn(NUM_EXPERTS, HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE)

    loaded = shell.load_weights(
        [
            (f"{CHECKPOINT_LAYER}.experts.gate_up_proj", gate_up),
            (f"{CHECKPOINT_LAYER}.experts.down_proj", down),
            (f"{CHECKPOINT_LAYER}.router.proj.weight", torch.randn(1)),
            ("model.language_model.embed_tokens.weight", torch.randn(1)),
        ]
    )

    expert_paths = (
        "experts.routed_experts.w13_weight",
        "experts.routed_experts.w2_weight",
    )
    assert {name for name, _ in shell.named_parameters()} == {
        f"model.layers.{layer_idx}.{path}"
        for layer_idx in range(NUM_LAYERS)
        for path in expert_paths
    }
    assert loaded == {f"model.layers.3.{path}" for path in expert_paths}
    experts = shell.get_routed_experts(3)
    assert torch.equal(experts.w13_weight, gate_up)
    assert torch.equal(experts.w2_weight, down)
    assert experts.activation == MoEActivation.GELU_TANH
    assert shell.get_experts_layer_indices() == tuple(range(NUM_LAYERS))


def test_attention_refuses_a_direct_launch_without_triton_attention(cpu_m2n):
    """A launch without --attention-backend stops before building the model.

    Why: vLLM then runs Gemma 4 with FA4 on Hopper, which is untested with
    AFD; every validated case and recipe passes TRITON_ATTN.
    """
    config = _m2n_config("attention")
    config.attention_config.backend = None

    with pytest.raises(RuntimeError, match="--attention-backend TRITON_ATTN"):
        _build(adapter.AFDGemma4ForCausalLM, config)


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("platform.is_cuda", lambda: False, "CUDA only"),
        ("afd.connector", "P2pNcclAFDConnector", "requires DeepEPM2NAFDConnector"),
        ("vllm.model_config.hf_text_config.num_experts", None, "MoE checkpoint"),
        ("vllm.parallel_config.tensor_parallel_size", 2, "tensor_parallel_size=1"),
        ("vllm.parallel_config.use_ubatching", True, "only with --enable-dbo"),
        ("vllm.parallel_config.enable_dbo", True, "DBO with the MTP assistant"),
        ("vllm.quant_config", SimpleNamespace(), "unquantized"),
        ("vllm.lora_config", SimpleNamespace(), "LoRA"),
        ("vllm.attention_config.backend", AttentionBackendEnum.FLASH_ATTN, "TRITON"),
        (
            "vllm.attention_config.backend_per_kind",
            {"full_attention": AttentionBackendEnum.FLASH_ATTN},
            "TRITON",
        ),
        ("vllm.speculative_config.use_gemma4_mtp", lambda: False, "assistant only"),
        ("afd.is_attention_server", False, "Attention role only"),
    ],
    ids=[
        "not-cuda",
        "p2p",
        "dense-checkpoint",
        "attention-tp2",
        "ubatching-without-dbo",
        "dbo-with-mtp",
        "quantized",
        "lora",
        "flash-attention",
        "flash-attention-full-layers",
        "other-speculator",
        "ffn-mtp",
    ],
)
def test_unsupported_modes_fail_closed(
    monkeypatch: pytest.MonkeyPatch, setting, value, message
):
    """Why: these modes are outside the validated CUDA DeepEP M2N scope; P2P
    and Attention TP > 1 would also return wrong outputs without an error, and
    attention backends other than TRITON_ATTN are untested. Another draft model
    may hold experts that no role would run, and the FFN role builds only the
    main model's experts. Microbatching without --enable-dbo and DBO with MTP
    have no E2E case."""
    scope = _attention_with_mtp_scope()
    *parents, field = setting.split(".")
    target = scope
    for parent in parents:
        target = getattr(target, parent)
    setattr(target, field, value)
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    with pytest.raises(RuntimeError, match=message):
        adapter._validate_supported_config(scope.vllm, scope.afd)


def test_attention_accepts_the_mtp_assistant(monkeypatch: pytest.MonkeyPatch):
    """Why: the assistant has no experts, so Attention runs all of it."""
    scope = _attention_with_mtp_scope()
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    adapter._validate_supported_config(scope.vllm, scope.afd)


def test_attention_accepts_dbo_without_mtp(monkeypatch: pytest.MonkeyPatch):
    """Why: graph + DBO has its own E2E case and recipe."""
    scope = _attention_with_mtp_scope()
    scope.vllm.speculative_config = None
    scope.vllm.parallel_config.enable_dbo = True
    scope.vllm.parallel_config.use_ubatching = True
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    adapter._validate_supported_config(scope.vllm, scope.afd)


def _attention_with_mtp_scope() -> SimpleNamespace:
    return SimpleNamespace(
        platform=SimpleNamespace(is_cuda=lambda: True),
        afd=SimpleNamespace(connector=DEEPEP_M2N_CONNECTOR, is_attention_server=True),
        vllm=SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=_text_config()),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, enable_dbo=False, use_ubatching=False
            ),
            quant_config=None,
            speculative_config=SimpleNamespace(use_gemma4_mtp=lambda: True),
            lora_config=None,
            attention_config=SimpleNamespace(
                backend=AttentionBackendEnum.TRITON_ATTN, backend_per_kind={}
            ),
        ),
    )
