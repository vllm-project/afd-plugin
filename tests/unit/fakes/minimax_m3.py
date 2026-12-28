# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Native MiniMax construction seams for CPU tests, without NPU arithmetic."""

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

from torch import nn

from afd_plugin.config import CAMP2P_CONNECTOR
from tests.unit.fakes.async_ffn import load_host_module
from tests.unit.fakes.vllm_config import npu_vllm_config


class TextConfig(SimpleNamespace):
    @classmethod
    def from_dict(cls, values):
        return cls(**values)


class Dense(nn.Module):
    def __init__(self, *, config, **kwargs):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden):
        return hidden + 1


class MoE(Dense):
    def forward(self, hidden):
        return hidden + 2


class Attention(nn.Module):
    def __init__(self, *, hidden_size, **kwargs):
        super().__init__()
        self.qkv_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class VisionTower(nn.Module):
    def __init__(self, *, text_hidden_size, **kwargs):
        super().__init__()
        self.proj = nn.Linear(text_hidden_size, text_hidden_size, bias=False)


class NativeCausalLM(nn.Module):
    def _set_moe_parameters(self):
        self.moe_layers = [
            layer.block_sparse_moe
            for layer in self.model.layers
            if layer.is_layer_sparse
        ]
        self.num_moe_layers = len(self.moe_layers)

    def load_weights(self, weights):
        return {name for name, _ in weights}


class NativeVL(nn.Module):
    def _mark_language_model(self, *args, **kwargs):
        return nullcontext()

    def _mark_tower_model(self, *args, **kwargs):
        return nullcontext()

    def _sync_moe_parameters(self):
        self.num_moe_layers = self.language_model.num_moe_layers

    def load_weights(self, weights):
        return {name for name, _ in weights}


class Transport:
    def __init__(self):
        self.messages = []

    def send_attn_output(self, hidden_states, context, **kwargs):
        self.messages.append((hidden_states, context.metadata))

    def recv_ffn_output(self, *, ref_tensor, ubatch_idx):
        return ref_tensor + 10


def minimax_config(*, role="attention", multimodal=False, lora_config=None, **options):
    config = npu_vllm_config(role=role, connector=CAMP2P_CONNECTOR, **options)
    text = TextConfig(
        architectures=["MiniMaxM3SparseForCausalLM"],
        hidden_size=8,
        vocab_size=16,
        num_hidden_layers=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        rotary_dim=4,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        dense_intermediate_size=16,
        mlp_layer_types=["dense", "sparse"],
        layer_types=["full_attention", "sparse_attention"],
        index_n_heads=2,
        index_head_dim=4,
        index_topk_blocks=2,
        index_block_size=8,
        index_local_blocks=1,
    )
    config.model_config.hf_text_config = text
    config.model_config.hf_config = (
        TextConfig(text_config=text, vision_config=TextConfig()) if multimodal else text
    )
    config.model_config.multimodal_config = SimpleNamespace(
        language_model_only=True, mm_encoder_tp_mode="weights"
    )
    config.model_config.max_model_len = 128
    config.quant_config = None
    config.cache_config = None
    config.lora_config = lora_config
    return config


def load_adapter(monkeypatch):
    def stub(name, **attributes):
        parent_name, _, leaf = name.rpartition(".")
        if parent_name and parent_name not in sys.modules:
            stub(parent_name)
        module = ModuleType(name)
        module.__path__ = []
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
        if parent_name:
            monkeypatch.setitem(vars(sys.modules[parent_name]), leaf, module)
        return module

    stub("transformers", PretrainedConfig=TextConfig)
    stub(
        "vllm.config",
        ModelConfig=SimpleNamespace,
        VllmConfig=SimpleNamespace,
        get_current_vllm_config=lambda: None,
    )
    stub("vllm.platforms", current_platform=SimpleNamespace(device_type="npu"))
    stub("vllm.distributed", get_tensor_model_parallel_rank=lambda: 0)
    stub(
        "vllm.forward_context",
        DPMetadata=SimpleNamespace,
        get_forward_context=lambda: SimpleNamespace(ubatch_idx=0),
    )
    stub("vllm.model_executor.layers.fused_moe")
    for name, attributes in (
        ("config", ("FusedMoEConfig", "FusedMoEParallelConfig", "FusedMoEQuantConfig")),
        ("fused_moe_method_base", ("FusedMoEMethodBase",)),
        ("routed_experts", ("RoutedExperts",)),
        ("router.fused_moe_router", ("FusedMoERouter",)),
        ("runner.moe_runner", ("MoERunner",)),
        ("runner.shared_experts", ("SharedExperts",)),
    ):
        stub(
            f"vllm.model_executor.layers.fused_moe.{name}",
            **{attribute: nn.Module for attribute in attributes},
        )
    monkeypatch.setattr(
        sys.modules["vllm.model_executor.layers.fused_moe.runner.shared_experts"],
        "SharedExpertsOrder",
        SimpleNamespace(MK_INTERNAL_OVERLAPPED=0),
        raising=False,
    )
    monkeypatch.setattr(
        sys.modules["vllm.model_executor.layers.fused_moe.config"],
        "RoutedScaleMode",
        SimpleNamespace(
            ROUTER="router",
            OUTPUT="output",
            OUTPUT_FP16_GUARD="output_fp16_guard",
        ),
        raising=False,
    )
    stub(
        "vllm.model_executor.layers.quantization.base_config", QuantizationConfig=object
    )
    stub("vllm.model_executor.models.utils", extract_layer_index=lambda prefix: 0)
    metadata = load_host_module(monkeypatch, "afd_plugin.connectors.metadata")
    stub(
        "afd_plugin.connectors",
        AFDConnectorFactory=SimpleNamespace(),
        AFDForwardContextMetadata=metadata.AFDForwardContextMetadata,
        AFDTransferContext=metadata.AFDTransferContext,
        AFDTransferMetadata=metadata.AFDTransferMetadata,
    )
    transport = Transport()
    context = SimpleNamespace(connector=transport, stage_idx=0)
    stub(
        "afd_plugin.forward_context",
        get_afd_metadata_from_forward_context=lambda: context,
    )
    stub(
        "afd_plugin.v1.worker.dbo",
        maybe_apply_dbo_yield=lambda hidden, **kwargs: hidden,
    )
    remote = load_host_module(monkeypatch, "afd_plugin.model_executor.ffn.remote")
    load_host_module(monkeypatch, "afd_plugin.model_executor.models.model_utils")
    native = stub(
        "vllm_ascend.models.minimax_m3.minimax_m3",
        MiniMaxM3DecoderLayer=nn.Module,
        MiniMaxM3Model=nn.Module,
        MiniMaxM3SparseForCausalLM=NativeCausalLM,
        MiniMaxM3MLP=Dense,
        MiniMaxM3MoE=MoE,
        MiniMaxM3Attention=Attention,
        MiniMaxM3SparseAttention=Attention,
        PPMissingLayer=nn.Identity,
        GemmaRMSNorm=lambda size, eps: nn.LayerNorm(size, eps=eps),
        VocabParallelEmbedding=lambda vocab, hidden, **kwargs: nn.Embedding(
            vocab, hidden
        ),
        ParallelLMHead=lambda vocab, hidden, **kwargs: nn.Linear(hidden, vocab),
        LogitsProcessor=lambda vocab: object(),
        support_torch_compile=lambda cls: cls,
        _get_text_config=lambda config: config.model_config.hf_text_config,
        _get_max_position_embeddings=lambda config: config.max_position_embeddings,
        _get_rope_parameters=lambda config: {},
        _sparse_attention_layer_ids=lambda config: {1},
        get_pp_group=lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        maybe_prefix=lambda prefix, name: f"{prefix}.{name}" if prefix else name,
        make_layers=lambda count, factory, prefix: (
            0,
            count,
            nn.ModuleList(factory(f"{prefix}.{i}") for i in range(count)),
        ),
        make_empty_intermediate_tensors_factory=lambda *args: None,
        make_pp_empty_intermediate_tensors=lambda *args: None,
    )
    stub(
        "vllm_ascend.models.minimax_m3.minimax_m3_vl",
        MiniMaxM3VLModel=nn.Module,
        MiniMaxM3SparseForConditionalGeneration=NativeVL,
        MiniMaxVLVisionModel=VisionTower,
        PretrainedConfig=TextConfig,
        maybe_prefix=native.maybe_prefix,
    )
    adapter = load_host_module(
        monkeypatch, "afd_plugin.model_executor.models.npu.minimax_m3"
    )
    return SimpleNamespace(
        adapter=adapter, transport=transport, proxy=remote.RemoteFFNProxy
    )
