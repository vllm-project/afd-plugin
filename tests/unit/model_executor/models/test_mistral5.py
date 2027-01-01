# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# mypy: disable-error-code="name-defined"
"""Mistral 5 Shortcut Latent MoE over DeepEP M2N: construction, overlap, weights."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip(
    "vllm.models.mistral.mistral5", reason="requires the mistral5 vLLM backport"
)

from torch import nn  # noqa: E402
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers.fused_moe import (  # noqa: E402
    config as moe_config_mod,
)
from vllm.model_executor.layers.fused_moe import (  # noqa: E402
    unquantized_fused_moe_method,
)
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (  # noqa: E402
    TritonExperts,
)
from vllm.model_executor.layers.fused_moe.oracle import (  # noqa: E402
    unquantized as unquantized_oracle,
)
from vllm.model_executor.layers.fused_moe.router import (  # noqa: E402
    gate_linear as gate_linear_mod,
)
from vllm.models.mistral.common.layer_pattern import (  # noqa: E402
    blocks_of_sublayers,
    parse_hybrid_layer_pattern,
)
from vllm.utils.torch_utils import direct_register_custom_op  # noqa: E402

from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from afd_plugin.connectors import AFDForwardContextMetadata  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import mistral5 as adapter  # noqa: E402
from tests.unit.fakes.platform import use_cpu_moe_factory  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

# Real mistralai/NemoChonk-Nano-95B-A7B-Preview pattern (72 sublayers -> 40 blocks).
NANO_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)
# Compact hybrid pattern covering dense (0), mixer-only (1), DSA+MoE (2), GDP+MoE (3).
TOY_PATTERN = "M-M*EME"
TOY_NUM_LAYERS = 4
TOY_MOE_BLOCKS = (2, 3)
NUM_EXPERTS = 8
TOP_K = 2
HIDDEN_SIZE = 32
LATENT_SIZE = 32
INTERMEDIATE_SIZE = 32
MOE_INTERMEDIATE_SIZE = 32
ROUTED_SCALE = 3.16
CLAMP_SCALE = 16.0
NUM_RESIDUAL_STREAMS = 3

# Representative tensor patterns from mistralai/NemoChonk-Nano-95B-A7B-Preview
# (consolidated.safetensors.index.json, 60861 tensors / 108 unique patterns).
# Sublayer 0/1 -> block 0 (GDP + dense), sublayer 5/6 -> block 3 (DSA + MoE),
# sublayer 7/8 -> block 4 (GDP + MoE).
NANO_CHECKPOINT_PATTERNS: dict[str | None, tuple[str, ...]] = {
    "attention": (
        "tok_embeddings.weight",
        "mm_embeddings.tok_embeddings.weight",
        "norm.weight",
        "output.weight",
        "wide_residual_readout.read_logit",
        "layers.0.attention.decay.A_log",
        "layers.0.attention.decay.dt_bias",
        "layers.0.attention.k_conv1d.weight",
        "layers.0.attention.o_norm.weight",
        "layers.0.attention.q_conv1d.weight",
        "layers.0.attention.v_conv1d.weight",
        "layers.0.attention.w_beta.weight",
        "layers.0.attention.w_decay.weight",
        "layers.0.attention.wk.qscale_weight",
        "layers.0.attention.wk.weight",
        "layers.0.attention.wo.qscale_weight",
        "layers.0.attention.wo.weight",
        "layers.0.attention.wo_gate.weight",
        "layers.0.attention.wq.qscale_weight",
        "layers.0.attention.wq.weight",
        "layers.0.attention.wv.qscale_weight",
        "layers.0.attention.wv.weight",
        "layers.0.attention_connection.reader.read_logit",
        "layers.0.attention_connection.writer.discount.retention_logit",
        "layers.0.attention_connection.writer.write_logit",
        "layers.0.attention_norm.weight",
        "layers.1.ffn.ffn.w1.qscale_weight",
        "layers.1.ffn.ffn.w1.weight",
        "layers.1.ffn.ffn.w2.qscale_weight",
        "layers.1.ffn.ffn.w2.weight",
        "layers.1.ffn_connection.reader.read_logit",
        "layers.1.ffn_connection.writer.discount.retention_logit",
        "layers.1.ffn_connection.writer.write_logit",
        "layers.1.ffn_norm.weight",
        "layers.5.attention.indexer.k_norm.bias",
        "layers.5.attention.indexer.k_norm.weight",
        "layers.5.attention.indexer.q_input_norm.bias",
        "layers.5.attention.indexer.q_input_norm.weight",
        "layers.5.attention.indexer.weights_proj.weight",
        "layers.5.attention.indexer.wk.weight",
        "layers.5.attention.indexer.wq_b.qscale_weight",
        "layers.5.attention.indexer.wq_b.weight",
        "layers.6.gate.weight",
        "layers.6.routed_expert_down_proj.weight",
        "layers.6.routed_expert_norm.weight",
        "layers.6.routed_expert_up_proj.weight",
        "layers.6.router_biases",
        "layers.6.shared_experts.w1.qscale_weight",
        "layers.6.shared_experts.w1.weight",
        "layers.6.shared_experts.w2.qscale_weight",
        "layers.6.shared_experts.w2.weight",
        "layers.6.shortcut_moe_pre_norm.weight",
        "layers.6.shortcut_moe_reader.read_logit",
    ),
    "ffn": (
        "layers.6.experts.0.w1.weight",
        "layers.6.experts.0.w1.weight_scale",
        "layers.6.experts.0.w2.weight",
        "layers.6.experts.0.w2.weight_scale",
        "layers.8.experts.511.w1.weight",
        "layers.8.experts.511.w2.weight",
    ),
    None: (
        "mtp_layers.0.experts.0.w1.weight",
        "mtp_layers.0.gate.weight",
        "mtp_linear.weight",
        "mtp_norm.weight",
        "patch_merger.merging_layer.weight",
        "pre_mm_projector_norm.weight",
        "vision_encoder.ln_pre.weight",
        "vision_encoder.transformer.layers.0.attention.wq.weight",
        "vision_language_adapter.w_in.weight",
        "vision_language_adapter.w_out.weight",
        "mm_embeddings.vision_encoder.ln_pre.weight",
        "mm_embeddings.patch_merger.merging_layer.weight",
        "mm_embeddings.pre_mm_projector_norm.weight",
        "mm_embeddings.vision_language_projection.0.weight",
        "vision_encoder.image_tokens_fake_quantizer.scale",
    ),
}


def _text_config(
    *,
    pattern: str = TOY_PATTERN,
    hidden_size: int = HIDDEN_SIZE,
    latent_size: int = LATENT_SIZE,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
) -> Any:
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    return SimpleNamespace(
        model_type="mistral5",
        architectures=["Mistral5ForCausalLM"],
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=INTERMEDIATE_SIZE,
        num_hidden_layers=len(layer_types),
        hybrid_layer_pattern=pattern,
        layer_types=layer_types,
        ffn_layer_types=ffn_layer_types,
        num_residual_streams=NUM_RESIDUAL_STREAMS,
        wide_residual_max_forget=0.1,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        n_routed_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_latent_size=latent_size,
        moe_intermediate_size=MOE_INTERMEDIATE_SIZE,
        n_shared_experts=1,
        routed_scaling_factor=ROUTED_SCALE,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        use_load_balancing_bias=True,
        router_bias_space="score",
        activation_tanh_clamp_scale=CLAMP_SCALE,
        index_topk=16,
    )


def _m2n_config(
    role: str,
    *,
    pattern: str = TOY_PATTERN,
    hidden_size: int = HIDDEN_SIZE,
    latent_size: int = LATENT_SIZE,
    tp_size: int = 1,
) -> Any:
    text_config = _text_config(
        pattern=pattern, hidden_size=hidden_size, latent_size=latent_size
    )
    config = attention_moe_vllm_config(
        connector=DEEPEP_M2N_CONNECTOR,
        compute_gate_on_attention=True,
        hf_config=text_config,
        hf_text_config=text_config,
        head_dtype=torch.float32,
        tensor_parallel_size=tp_size,
    )
    config.additional_config["afd"]["role"] = role
    return config


def _build(model_cls: type[nn.Module], config: Any) -> nn.Module:
    with set_current_vllm_config(config):
        return model_cls(vllm_config=config)


class _StubGDPAttention(nn.Module):
    """CPU stand-in for MistralGDPAttention, whose CUDA kernels need a GPU."""

    def __init__(self, *, vllm_config: Any, prefix: str, reduce_results: bool = True):
        super().__init__()
        self.prefix = prefix
        self.wqkv_gate = nn.Linear(
            vllm_config.model_config.hf_text_config.hidden_size,
            vllm_config.model_config.hf_text_config.hidden_size,
            bias=False,
        )
        self.o_proj = nn.Linear(
            vllm_config.model_config.hf_text_config.hidden_size,
            vllm_config.model_config.hf_text_config.hidden_size,
            bias=False,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        qkv_gate_input: Any = None,
    ) -> torch.Tensor:
        del positions, qkv_gate_input
        return self.o_proj(hidden_states)


class _StubSparseMQAAttention(nn.Module):
    """CPU stand-in for MistralSparseMQAAttention."""

    def __init__(
        self,
        *,
        vllm_config: Any,
        config: Any,
        topk_indices_buffer: Any,
        has_indexer: bool,
        prefix: str,
        reduce_results: bool = True,
    ):
        super().__init__()
        del vllm_config, topk_indices_buffer, reduce_results
        self.prefix = prefix
        self.indexer = object() if has_indexer else None
        self.qkv_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del normed_hidden_states
        return self.o_proj(hidden_states)


@pytest.fixture
def cpu_m2n(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build Mistral 5 modules on CPU as one CUDA DeepEP M2N rank."""
    use_cpu_moe_factory(monkeypatch)
    single_rank = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    for group in ("_TP", "_PP", "_DP", "_PCP", "_EP"):
        monkeypatch.setattr(parallel_state, group, single_rank)
    monkeypatch.setattr(remote, "current_platform", SimpleNamespace(device_type="cuda"))
    for module in (adapter, adapter.native):
        monkeypatch.setattr(
            module,
            "current_platform",
            SimpleNamespace(is_cuda=lambda: True, device_type="cpu"),
        )
    # Patch only moe_config_mod's platform reference (not global current_platform)
    # so linear layers keep F.linear on GPU-less hosts while FusedMoEConfig
    # accepts non-gated CLAMPED_RELU2_NO_MUL.
    cpu_platform = SimpleNamespace(
        is_cuda=lambda: False,
        is_cuda_alike=lambda: False,
        is_rocm=lambda: False,
        is_xpu=lambda: False,
        is_cpu=lambda: True,
        is_tpu=lambda: False,
        is_out_of_tree=lambda: False,
        is_device_capability=lambda *a, **k: False,
        is_device_capability_family=lambda *a, **k: False,
    )
    for mod in (moe_config_mod, gate_linear_mod):
        monkeypatch.setattr(mod, "current_platform", cpu_platform)
    # On CPU-only hosts without a GPU, CPUUnquantizedExperts rejects non-gated
    # CLAMPED_RELU2_NO_MUL; select TritonExperts so FFN weight shapes/loading run.
    for mod in (unquantized_oracle, unquantized_fused_moe_method):
        monkeypatch.setattr(
            mod,
            "select_unquantized_moe_backend",
            lambda *a, **k: (
                unquantized_oracle.UnquantizedMoeBackend.TRITON,
                TritonExperts,
            ),
        )
    monkeypatch.setattr(adapter.native, "MistralGDPAttention", _StubGDPAttention)
    monkeypatch.setattr(
        adapter.native, "MistralSparseMQAAttention", _StubSparseMQAAttention
    )
    monkeypatch.setattr(
        adapter.native,
        "is_fused_allreduce_wide_residual_enabled",
        lambda *a, **k: False,
    )
    monkeypatch.setattr(
        adapter,
        "direct_register_custom_op",
        lambda **kwargs: direct_register_custom_op(**{**kwargs, "dispatch_key": "CPU"}),
    )


def test_real_checkpoint_tensors_split_between_the_roles(cpu_m2n, monkeypatch) -> None:
    """Over every Nano tensor pattern, Attention keeps non-expert text tensors,
    FFN keeps only routed experts, and both drop vision and MTP tensors.

    Why: duplicated weights waste GPU memory across roles, while missed weights
    leave parameters uninitialized.
    """
    monkeypatch.setattr(adapter, "fused_moe", remote.fused_moe)
    attn_config = _m2n_config("attention", pattern=NANO_PATTERN)
    ffn_config = _m2n_config("ffn", pattern=NANO_PATTERN)
    attn_model = _build(adapter.AFDMistral5ForCausalLM, attn_config)
    ffn_model = _build(adapter.AFDMistral5RoutedExperts, ffn_config)
    roles = {(True, False): "attention", (False, True): "ffn", (False, False): None}

    owners = {
        name: roles.get(
            (
                not attn_model.is_unused_checkpoint_weight(name),
                not ffn_model.is_unused_checkpoint_weight(name),
            ),
            "both",
        )
        for names in NANO_CHECKPOINT_PATTERNS.values()
        for name in names
    }

    assert owners == {
        name: owner
        for owner, names in NANO_CHECKPOINT_PATTERNS.items()
        for name in names
    }
    expected_moe_blocks = tuple(
        idx
        for idx, ffn in enumerate(parse_hybrid_layer_pattern(NANO_PATTERN)[1])
        if ffn == "moe"
    )
    assert len(expected_moe_blocks) == NANO_PATTERN.count("E") == 28
    assert attn_model.get_experts_layer_indices() == expected_moe_blocks
    assert ffn_model.get_experts_layer_indices() == expected_moe_blocks


def test_attention_builds_weightless_remote_experts_and_loads_text_weights(
    cpu_m2n,
) -> None:
    """Attention builds Mistral 5 with zero expert parameters, keeps SP wide
    residual disabled, and skips expert/vision/MTP tensors while loading.

    Why: the FFN role owns every routed expert tensor, while Attention owns
    mixers, wide residuals, dense FFNs, gates, latent projections, and shared
    experts.
    """
    config = _m2n_config("attention")
    model = _build(adapter.AFDMistral5ForCausalLM, config)

    names = [name for name, _ in model.named_parameters()]
    assert not any(".mlp.experts." in name for name in names)
    assert "model.layers.2.mlp.gate.weight" in names
    assert "model.layers.2.mlp.router_biases" in names
    assert "model.layers.2.mlp.routed_expert_down_proj.weight" in names
    assert "model.layers.2.mlp.routed_expert_norm.weight" in names
    assert "model.layers.2.mlp.routed_expert_up_proj.weight" in names
    assert "model.layers.2.mlp.shared_experts.w1.weight" in names
    assert model.model.sp_residual is None
    assert model.get_experts_layer_indices() == TOY_MOE_BLOCKS
    assert config.compilation_config.static_all_moe_layers == [
        f"model.layers.{layer_idx}.mlp.experts" for layer_idx in TOY_MOE_BLOCKS
    ]

    # Sublayer 4 in TOY_PATTERN ("M-M*EME") is the MoE FFN of block 2.
    assert blocks_of_sublayers(TOY_PATTERN)[4] == 2
    gate_w = torch.randn(NUM_EXPERTS, HIDDEN_SIZE)
    bias = torch.randn(NUM_EXPERTS)
    down_w = torch.randn(LATENT_SIZE, HIDDEN_SIZE)
    loaded = model.load_weights(
        [
            ("layers.4.gate.weight", gate_w),
            ("layers.4.router_biases", bias),
            ("layers.4.routed_expert_down_proj.weight", down_w),
            ("layers.4.experts.0.w1.weight", torch.randn(2, 2)),
            ("layers.4.experts.0.w2.weight", torch.randn(2, 2)),
            ("mtp_layers.0.gate.weight", torch.randn(2, 2)),
            ("vision_encoder.ln_pre.weight", torch.randn(2)),
        ]
    )

    assert loaded == {
        "model.layers.2.mlp.gate.weight",
        "model.layers.2.mlp.router_biases",
        "model.layers.2.mlp.routed_expert_down_proj.weight",
    }
    moe = model.model.layers[2].mlp
    assert torch.equal(moe.gate.weight, gate_w)
    assert torch.equal(moe.router_biases, bias)
    assert torch.equal(moe.routed_expert_down_proj.weight, down_w)


def test_fused_shortcut_projections_match_unfused_gate_and_down_proj(cpu_m2n) -> None:
    """Fusing gate and routed_expert_down_proj preserves exact numerical output,
    shares backing storage (zero duplicate weight copies), and stays coherent
    across in-place weight reloads.
    """
    config = _m2n_config("attention", hidden_size=HIDDEN_SIZE, latent_size=16)
    model = _build(adapter.AFDMistral5ForCausalLM, config)
    layer = model.model.layers[2]
    assert isinstance(layer, adapter.AFDMistral5DecoderLayer)
    torch.manual_seed(7)
    gate_w = torch.randn(NUM_EXPERTS, HIDDEN_SIZE)
    down_w = torch.randn(16, HIDDEN_SIZE)
    x = torch.randn(5, HIDDEN_SIZE)

    with torch.no_grad():
        layer.mlp.gate.weight.copy_(gate_w)
        layer.mlp.routed_expert_down_proj.weight.copy_(down_w)
    ref_logits = torch.nn.functional.linear(x, gate_w).float()
    ref_latent = torch.nn.functional.linear(x, down_w)

    assert model.model.fuse_shortcut_projections() == len(TOY_MOE_BLOCKS)
    # Re-fusing is a no-op and keeps gate/down_proj aliased into the fused tensor.
    assert model.model.fuse_shortcut_projections() == len(TOY_MOE_BLOCKS)
    assert torch.equal(layer.mlp.gate.weight, gate_w)
    assert torch.equal(layer.mlp.routed_expert_down_proj.weight, down_w)

    fused_logits, fused_latent = layer.mlp._compute_shortcut_projections(x, x)
    assert fused_logits.dtype == torch.float32
    assert fused_latent.is_contiguous()
    assert torch.allclose(fused_logits, ref_logits, atol=1e-5)
    assert torch.allclose(fused_latent, ref_latent, atol=1e-5)

    # In-place weight reload updates the fused buffer without re-allocating.
    new_gate_w = torch.randn(NUM_EXPERTS, HIDDEN_SIZE)
    new_down_w = torch.randn(16, HIDDEN_SIZE)
    model.load_weights(
        [
            ("layers.4.gate.weight", new_gate_w),
            ("layers.4.routed_expert_down_proj.weight", new_down_w),
        ]
    )
    reloaded_logits, reloaded_latent = layer.mlp._compute_shortcut_projections(x, x)
    assert torch.allclose(
        reloaded_logits, torch.nn.functional.linear(x, new_gate_w).float(), atol=1e-5
    )
    assert torch.allclose(
        reloaded_latent, torch.nn.functional.linear(x, new_down_w), atol=1e-5
    )


def test_conditional_generation_requires_language_model_only_and_wraps_afd_text_model(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The multimodal checkpoint wrapper rejects missing --language-model-only
    and redirects Pixtral's language_model lookup to AFDMistral5ForCausalLM
    without mutating the caller's text_config.
    """
    text_config = _text_config()
    vision_config = SimpleNamespace(
        to_dict=lambda: {}, projector_gelu_tanh_approximate=False
    )
    hf_config = SimpleNamespace(
        architectures=["Mistral5ForConditionalGeneration"],
        text_config=text_config,
        vision_config=vision_config,
    )
    config = attention_moe_vllm_config(
        connector=DEEPEP_M2N_CONNECTOR,
        compute_gate_on_attention=True,
        hf_config=hf_config,
        hf_text_config=text_config,
        head_dtype=torch.float32,
    )
    config.additional_config["afd"]["role"] = "attention"
    config.model_config.multimodal_config = SimpleNamespace(language_model_only=False)

    with pytest.raises(RuntimeError, match="--language-model-only"):
        _build(adapter.AFDMistral5ForConditionalGeneration, config)

    config.model_config.multimodal_config = SimpleNamespace(language_model_only=True)
    seen_arch: list[list[str]] = []

    def fake_parent_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        seen_arch.append(
            list(vllm_config.model_config.hf_config.text_config.architectures)
        )
        self.language_model = _build(adapter.AFDMistral5ForCausalLM, vllm_config)

    monkeypatch.setattr(
        adapter.native.Mistral5ForConditionalGeneration, "__init__", fake_parent_init
    )
    wrapper = _build(adapter.AFDMistral5ForConditionalGeneration, config)

    assert seen_arch == [["AFDMistral5ForCausalLM"]]
    assert text_config.architectures == ["Mistral5ForCausalLM"]
    assert wrapper.afd_inner_model() is wrapper.language_model.model
    assert wrapper.get_experts_layer_indices() == TOY_MOE_BLOCKS
    assert wrapper.is_unused_checkpoint_weight("layers.4.experts.0.w1.weight") is True
    assert wrapper.is_unused_checkpoint_weight("layers.4.gate.weight") is False


def test_shortcut_decoder_layer_dispatches_before_mixer_and_combines_after_shared(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a Mistral 5 MoE layer, Shortcut dispatch runs strictly before Mixer,
    combine runs strictly after Shared Expert, and the latent payload and final
    wide-residual update match native Shortcut Latent MoE math.

    Why: overlapping Attention + Shared with remote routed experts without DBO
    depends on this exact call order and latent-width wire contract.
    """
    config = _m2n_config("attention", hidden_size=HIDDEN_SIZE, latent_size=16)
    model = _build(adapter.AFDMistral5ForCausalLM, config)
    layer = model.model.layers[2]
    assert isinstance(layer, adapter.AFDMistral5DecoderLayer)
    # Deterministic non-zero weights so residual math is non-trivial.
    torch.manual_seed(0)
    with torch.no_grad():
        for param in layer.parameters():
            param.normal_(0.0, 0.1)

    events: list[str] = []
    sent: dict[str, Any] = {}
    returned_latent = torch.randn(3, 16)

    orig_attn = layer.self_attn.forward

    def cpu_shared_forward(x: torch.Tensor) -> torch.Tensor:
        # ClampedReLU2FeedForward uses a CUDA Triton kernel; compute the same
        # clamped squared-ReLU MLP in PyTorch on CPU-only hosts.
        h, _ = layer.mlp.shared_experts.w1(x)
        h = torch.relu(h).square()
        h = CLAMP_SCALE * torch.tanh(h / CLAMP_SCALE)
        out, _ = layer.mlp.shared_experts.w2(h)
        return out

    def recorded_attn(*args, **kwargs):
        events.append("mixer")
        return orig_attn(*args, **kwargs)

    def recorded_shared(x: torch.Tensor) -> torch.Tensor:
        events.append("shared")
        return cpu_shared_forward(x)

    class _FakeConnector(adapter.AFDRoutedExpertsConnector):
        def __init__(self) -> None:
            pass

        @property
        def topk_idx_dtype(self) -> torch.dtype:
            return torch.int64

        def send_attn_output(
            self, hidden_states, context, *, topk_ids, topk_weights, **kwargs
        ):
            del kwargs
            events.append("dispatch")
            sent["hidden_states"] = hidden_states.clone()
            sent["layer_idx"] = context.metadata.layer_idx
            sent["stage_idx"] = context.metadata.stage_idx
            sent["topk_ids"] = topk_ids.clone()
            sent["topk_weights"] = topk_weights.clone()

        def recv_ffn_output(self, ref_tensor, ubatch_idx=0, **kwargs):
            del kwargs
            events.append("combine")
            assert ref_tensor.shape == returned_latent.shape
            assert ubatch_idx == 0
            return returned_latent

        # Abstract methods unused by this Attention-side layer test.
        @classmethod
        def parse_extra_config(cls, raw):
            raise NotImplementedError

        def close(self) -> None:
            pass

        def init_afd_connector(self, **kwargs) -> None:
            pass

        @property
        def is_initialized(self) -> bool:
            return True

        def recv_attn_output(self, ubatch_idx=0, **kwargs):
            raise NotImplementedError

        def send_ffn_output(self, ffn_output, context, **kwargs) -> None:
            raise NotImplementedError

        @property
        def max_received_rows(self) -> tuple[int, int]:
            return (0, 0)

        def run_experts(self, payload, experts):
            raise NotImplementedError

        def synchronize_lanes(self) -> None:
            pass

    monkeypatch.setattr(layer.self_attn, "forward", recorded_attn)
    monkeypatch.setattr(layer.mlp.shared_experts, "forward", recorded_shared)
    afd_metadata = AFDForwardContextMetadata(
        connector=_FakeConnector(),
        stage_idx=0,
        tokens_lens=[3],
        tokens_start_loc=[0],
        requests_start_loc=[0],
        num_stages=1,
    )
    fake_fc = SimpleNamespace(
        no_compile_layers={layer.mlp.experts.layer_name: layer.mlp.experts},
        is_padding=None,
    )
    for module in (adapter, remote):
        monkeypatch.setattr(module, "get_forward_context", lambda: fake_fc)
    monkeypatch.setattr(
        remote, "get_afd_metadata_from_forward_context", lambda: afd_metadata
    )

    positions = torch.arange(3, dtype=torch.long)
    residual_streams = torch.randn(3, HIDDEN_SIZE * NUM_RESIDUAL_STREAMS)
    # Run standalone layer (no next_wide_reads) to verify the final write directly.
    layer.next_wide_reads = None
    out_streams, next_input = layer(positions, residual_streams)

    assert next_input is None
    assert events == ["dispatch", "mixer", "shared", "combine"]
    assert sent["layer_idx"] == 2
    assert sent["stage_idx"] == 0
    assert sent["hidden_states"].shape == (3, 16)
    assert sent["topk_ids"].shape == (3, TOP_K)
    assert sent["topk_ids"].dtype is torch.int64
    assert sent["topk_weights"].shape == (3, TOP_K)
    # Normalized sigmoid weights scaled by routed_scaling_factor once.
    assert torch.allclose(
        sent["topk_weights"].sum(dim=-1),
        torch.full((3,), ROUTED_SCALE),
        atol=1e-4,
    )

    # Verify exact numerical parity against manual Shortcut reference.
    _, (mixer_in, shortcut_in) = adapter.wide_reads(
        residual_streams, layer.input_reads()
    )
    ref_mixer = orig_attn(mixer_in[1], normed_hidden_states=mixer_in[0])
    ref_streams, (ref_ffn,) = layer.attention_wide_residual.write_and_read(
        residual_streams,
        ref_mixer,
        None,
        (
            adapter.native.WideRead(
                layer.ffn_wide_residual,
                layer.post_attention_layernorm,
                layer.mlp.shared_experts.w1,
                store_normed=False,
            ),
        ),
        reduce_update=False,
    )
    ref_shared = cpu_shared_forward(ref_ffn[1])
    ref_routed, _ = layer.mlp.routed_expert_up_proj(
        layer.mlp.routed_expert_norm(returned_latent)
    )
    ref_out = layer.ffn_wide_residual.write(ref_streams, ref_routed + ref_shared)
    assert torch.allclose(out_streams, ref_out, atol=1e-5)


def test_native_decoder_layer_gives_the_shortcut_only_to_the_moe_block(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
) -> None:
    """vLLM's decoder layer passes ``block_input[1]`` to ``mlp`` and reads it
    nowhere else.

    Why: AFDMistral5DecoderLayer puts the dispatched tensor there and runs this
    native forward. Any other use would give wrong output without an error.
    """
    model = _build(
        adapter.AFDMistral5ForCausalLM,
        _m2n_config("attention", hidden_size=HIDDEN_SIZE, latent_size=16),
    )
    layer = model.model.layers[2]
    layer.next_wide_reads = None
    residual_streams = torch.randn(3, HIDDEN_SIZE * NUM_RESIDUAL_STREAMS)
    _, block_input = adapter.wide_reads(residual_streams, layer.input_reads())
    # Not tensors: any computation on them raises.
    shortcut, down_proj_input = object(), object()
    received: list[tuple[Any, ...]] = []

    def recorded_moe(ffn_input, *shortcut_args, **kwargs):
        received.append((*shortcut_args, kwargs))
        return torch.zeros_like(ffn_input), torch.zeros_like(ffn_input)

    monkeypatch.setattr(layer.mlp, "forward", recorded_moe)
    adapter.native.Mistral5DecoderLayer.forward(
        layer,
        torch.arange(3, dtype=torch.long),
        residual_streams,
        (block_input[0], (shortcut, down_proj_input)),
    )

    assert received == [
        (shortcut, down_proj_input, {"scatter": None, "gather_routed": None})
    ]


def test_building_an_afd_model_restores_vllm_classes(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The names AFD replaces while it builds are vLLM's again afterwards, also
    when the build fails.

    Why: a leaked name would put AFD blocks into a native Mistral 5 model.
    """
    names = (
        "Mistral5Model",
        "Mistral5DecoderLayer",
        "MistralLatentMoE",
        "make_sp_residual",
    )
    native_objects = {name: getattr(adapter.native, name) for name in names}
    config = _m2n_config("attention")
    model = _build(adapter.AFDMistral5ForCausalLM, config)
    assert isinstance(model.model.layers[2].mlp, adapter.AFDMistralLatentMoE)
    assert {name: getattr(adapter.native, name) for name in names} == native_objects

    def failing_layers(*args, **kwargs):
        # The replacement is active here.
        assert adapter.native.MistralLatentMoE is adapter.AFDMistralLatentMoE
        raise RuntimeError("layer failed")

    monkeypatch.setattr(adapter.native, "make_layers", failing_layers)
    with pytest.raises(RuntimeError, match="layer failed"):
        _build(adapter.AFDMistral5ForCausalLM, config)
    assert {name: getattr(adapter.native, name) for name in names} == native_objects


def test_shortcut_dispatch_tp2_slices_padding_mask_and_unroutes_tp_padding(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At Attention TP=2, rank 1 receives rows [3, 4, PAD] for 5 tokens, slices
    ForwardContext.is_padding to its local slice, and unroutes padding rows.
    """
    tp_rank1 = SimpleNamespace(world_size=2, rank_in_group=1)
    monkeypatch.setattr(parallel_state, "_TP", tp_rank1)
    config = _m2n_config(
        "attention", hidden_size=HIDDEN_SIZE, latent_size=16, tp_size=2
    )
    # Build layers under TP=1 so linear weights stay unsharded, then test
    # _select_shortcut_topk under TP=2 rank 1.
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    model = _build(adapter.AFDMistral5ForCausalLM, config)
    runner = model.model.layers[2].mlp.experts
    monkeypatch.setattr(parallel_state, "_TP", tp_rank1)

    # 5 total tokens (rows 0..3 live, row 4 graph-padded), split across TP=2 ->
    # local_tokens=3: rank 1 holds global rows [3 (live), 4 (graph-pad), 5 (tp-pad)].
    is_padding = torch.tensor([False, False, False, False, True], dtype=torch.bool)
    fake_fc = SimpleNamespace(no_compile_layers={}, is_padding=is_padding)
    for module in (adapter, remote):
        monkeypatch.setattr(module, "get_forward_context", lambda: fake_fc)
    monkeypatch.setattr(
        adapter,
        "get_moe_padding_mask",
        lambda n: fake_fc.is_padding[:n] if fake_fc.is_padding is not None else None,
    )
    monkeypatch.setattr(
        adapter.native_moe,
        "get_moe_padding_mask",
        lambda n: fake_fc.is_padding[:n] if fake_fc.is_padding is not None else None,
    )

    afd_metadata = AFDForwardContextMetadata(
        connector=SimpleNamespace(),
        stage_idx=0,
        tokens_lens=[5],
        tokens_start_loc=[0],
        requests_start_loc=[0],
        num_stages=1,
    )
    routed_local = torch.randn(3, 16)
    router_logits = torch.randn(3, NUM_EXPERTS)
    with torch.no_grad():
        model.model.layers[2].mlp.router_biases.zero_()

    weights, ids = adapter._select_shortcut_topk(
        runner, routed_local, router_logits, afd_metadata=afd_metadata
    )

    # Row 0 (global 3): live; rows 1 (global 4) and 2 (global 5): unrouted.
    assert (ids[0] >= 0).all()
    assert torch.allclose(weights[0].sum(), torch.tensor(ROUTED_SCALE), atol=1e-4)
    assert (ids[1] == -1).all() and (weights[1] == 0.0).all()
    assert (ids[2] == -1).all() and (weights[2] == 0.0).all()
    assert fake_fc.is_padding is is_padding


def test_ffn_shell_builds_and_loads_only_latent_routed_experts(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FFN shell builds only MoE blocks' latent experts (CLAMPED_RELU2_NO_MUL),
    maps consolidated sublayer keys to decoder blocks, and ignores everything else.
    """
    monkeypatch.setattr(adapter, "fused_moe", remote.fused_moe)
    shell = _build(
        adapter.AFDMistral5RoutedExperts,
        _m2n_config("ffn", hidden_size=64, latent_size=32),
    )

    assert shell.get_experts_layer_indices() == TOY_MOE_BLOCKS
    assert list(shell.model.layers[0].parameters()) == []
    assert list(shell.model.layers[1].parameters()) == []
    experts = shell.get_routed_experts(2)
    assert experts.activation == MoEActivation.CLAMPED_RELU2_NO_MUL
    # Latent width (32), NOT full hidden_size (64).
    assert experts.w13_weight.shape == (NUM_EXPERTS, MOE_INTERMEDIATE_SIZE, 32)
    assert experts.w2_weight.shape == (NUM_EXPERTS, 32, MOE_INTERMEDIATE_SIZE)

    # Sublayer 4 in TOY_PATTERN ("M-M*EME") maps to block 2.
    w1_e0 = torch.randn(MOE_INTERMEDIATE_SIZE, 32)
    w2_e0 = torch.randn(32, MOE_INTERMEDIATE_SIZE)
    loaded = shell.load_weights(
        [
            ("layers.4.experts.0.w1.weight", w1_e0),
            ("layers.4.experts.0.w2.weight", w2_e0),
            ("layers.4.gate.weight", torch.randn(1)),
            ("layers.4.shared_experts.w1.weight", torch.randn(1)),
            ("tok_embeddings.weight", torch.randn(1)),
            ("vision_encoder.ln_pre.weight", torch.randn(1)),
            ("mtp_layers.0.experts.0.w1.weight", torch.randn(1)),
        ]
    )

    assert loaded == {
        "model.layers.2.mlp.experts.routed_experts.w13_weight",
        "model.layers.2.mlp.experts.routed_experts.w2_weight",
    }
    assert torch.equal(experts.w13_weight[0], w1_e0)
    assert torch.equal(experts.w2_weight[0], w2_e0)


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("platform.is_cuda", lambda: False, "CUDA only"),
        ("afd.connector", "CAMP2pAFDConnector", "requires DeepEPM2NAFDConnector"),
        ("afd.compute_gate_on_attention", False, "compute_gate_on_attention=true"),
        ("vllm.parallel_config.enable_dbo", True, "DBO/ubatching"),
        ("vllm.parallel_config.use_ubatching", True, "DBO/ubatching"),
        (
            "vllm.model_config.hf_text_config.ffn_layer_types",
            ["dense"] * 4,
            "MoE layer",
        ),
        ("vllm.model_config.hf_text_config.moe_latent_size", None, "moe_latent_size"),
        ("vllm.speculative_config", SimpleNamespace(), "speculative decoding"),
        ("vllm.lora_config", SimpleNamespace(), "LoRA"),
    ],
    ids=[
        "not-cuda",
        "other-connector",
        "gate-on-ffn",
        "dbo",
        "ubatching",
        "dense-only",
        "missing-latent-size",
        "speculative",
        "lora",
    ],
)
def test_unsupported_modes_fail_closed(
    monkeypatch: pytest.MonkeyPatch, setting: str, value: Any, message: str
) -> None:
    """Unsupported deployment combinations fail before model construction."""
    scope = SimpleNamespace(
        platform=SimpleNamespace(is_cuda=lambda: True),
        afd=SimpleNamespace(
            connector=DEEPEP_M2N_CONNECTOR,
            compute_gate_on_attention=True,
        ),
        vllm=SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=_text_config()),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, enable_dbo=False, use_ubatching=False
            ),
            quant_config=None,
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
        adapter._validate_supported_config(scope.vllm, scope.afd)
