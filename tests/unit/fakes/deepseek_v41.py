# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU doubles for 86f638ed V4.1 model seams; no NPU arithmetic is simulated."""

from __future__ import annotations

import sys
from enum import Enum
from io import BytesIO
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch import nn

from tests.unit.fakes.async_ffn import load_host_module
from tests.unit.fakes.vllm_config import npu_vllm_config


class GraphMode(Enum):
    NONE = 0
    FULL = 1


class Linear(nn.Linear):
    def __init__(self, in_features, out_features, **kwargs):
        super().__init__(in_features, out_features, bias=False)

    @property
    def weight_fp32(self):
        return self.weight.float()


class Attention(nn.Module):
    def __init__(self, *, config, **kwargs):
        super().__init__()
        self.wq = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.dsa_attn = SimpleNamespace(dsa_attn=SimpleNamespace(impl=object()))


class SharedMLP(nn.Module):
    def __init__(self, *, hidden_size, intermediate_size, **kwargs):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, intermediate_size * 2, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden):
        return torch.zeros_like(hidden)


class MoE(nn.Module):
    def __init__(self, *, config, prefix, **kwargs):
        super().__init__()
        self.config = config
        self.gate = Linear(config.hidden_size, config.n_routed_experts)
        self.experts = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.shared_experts = (
            SharedMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size,
            )
            if config.n_shared_experts is not None
            else None
        )


class Engram(nn.Module):
    def __init__(self, config, quant, prefix):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)


class NativeLayer(nn.Module):
    attention_cls = Attention

    def _enable_wo_b_mm_reduce_scatter(self):
        return False

    # Exercise only the MoE handoff. Native keyword-only mhc_state and
    # next_layer drive fused HC execution, which is outside this host fake.
    def forward(
        self, positions, hidden_states, pre_mix, llama_4_scaling=None, input_ids=None
    ):
        result = self.mlp(
            hidden_states,
            input_ids=input_ids,
            already_sequence_parallel=self.use_sequence_parallel,
        )
        return result, pre_mix


class NativeModel(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.has_engram = vllm_config.engram_config is not None
        self.layers = nn.ModuleList(
            self.decoder_layer_cls(vllm_config, f"{prefix}.layers.{i}")
            for i in range(self.config.num_hidden_layers)
        )
        self.decoder_replay_layers = (
            None
            if vllm_config.parallel_config.use_ubatching
            else SimpleNamespace(window=self.config.sliding_window)
        )
        self.shared_attention_state = SimpleNamespace()
        # Ascend releases attached Engram resources if initialization fails
        # through this final constructor hook.
        try:
            self._init_routing_input_ids_cache(vllm_config)
        except BaseException:
            if self.has_engram:
                vllm_config.engram_config.offload_pool.close()
            raise
        self.make_empty_intermediate_tensors = self._make_empty_intermediate_tensors

    def _init_routing_input_ids_cache(self, vllm_config):
        for layer in self.layers:
            assert layer.mlp.experts.router is not None

    def forward(self, input_ids, positions, intermediate_tensors, **kwargs):
        # 86f638ed dispatches directly through the replay object. The state
        # and metadata for that invocation must follow the active microbatch.
        layers = self.decoder_replay_layers
        assert layers is not None
        return layers.forward(
            *intermediate_tensors,
            positions,
            input_ids,
            num_late_aux=0,
            image_token_mask=None,
        )

    def _make_empty_intermediate_tensors(self, batch_size, dtype, device):
        return torch.empty(
            batch_size,
            self.hc_mult,
            self.config.hidden_size,
            dtype=dtype,
            device=device,
        )


class NativeCausalLM(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.model = self.model_cls(vllm_config=vllm_config, prefix=f"{prefix}model")
        self.config = self.model.config
        self.loaded_weights = []

    def load_weights(self, weights):
        self.loaded_weights = list(weights)
        return {name for name, _ in self.loaded_weights}


class ReplayState:
    def __init__(self, config, layers, device):
        self.layers = layers
        self.slots = None
        self.keeps_rows = np.zeros(config.scheduler_config.max_num_seqs, dtype=np.bool_)
        self.has_mm_req = np.zeros_like(self.keeps_rows)
        self.config = config

    def _initialize(self, inputs):
        self.slots = object()

    def _build_replay_plan(self, inputs):
        lens = np.diff(inputs.batch.query_start_loc_np)
        trim = (
            inputs.batch.is_prefilling_np
            & ~self.keeps_rows[inputs.batch.idx_mapping_np]
        )
        kept = np.where(trim, np.minimum(lens, self.layers.window), lens)
        skip_all_local = getattr(inputs, "skip_all_local", False)
        if skip_all_local:
            # Native DP coordination retains one row in case a peer vetoes.
            kept = np.ones_like(lens)
        return SimpleNamespace(
            kept_lens=kept,
            num_tokens=int(kept.sum()),
            requires_compaction=bool((kept < lens).any()),
            uses_pcp_replay=False,
            skip_all_local=skip_all_local,
            decoder_replay_floor=getattr(inputs, "decoder_replay_floor", None),
        )

    def _coordinate_replay_across_dp(self, plan):
        raise AssertionError("independent AFD DP must never rendezvous here")

    def _prepare_floor_replay(self, inputs, plan):
        self.layers.context_factory = lambda: plan.decoder_replay_floor

    def _prepare_compact_replay(self, inputs, plan):
        offsets = inputs.batch.query_start_loc_np
        self.layers.rows = np.concatenate(
            [
                np.arange(end - kept, end)
                for end, kept in zip(offsets[1:], plan.kept_lens, strict=True)
            ]
        )
        self.layers.context_factory = lambda: None


class BaseModelState:
    def __init__(self, config, model, encoder_cache, device):
        self.max_num_reqs = config.scheduler_config.max_num_seqs


class NativeEngramState(BaseModelState):
    pass


class CpuGpuBuffer:
    def __init__(self, size, *, dtype, device, pin_memory):
        self.np = np.zeros(size, dtype=np.int32)
        self.gpu = torch.zeros(size, dtype=dtype, device=device)


def config_for_role(role="attention", *, small=False, engram=False):
    config = npu_vllm_config(
        role=role,
        connector="CAMAsyncMegaAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        num_attention_ranks=2,
        num_ffn_ranks=2,
        extra_config={"attn_ranks_per_dp": 1},
        data_parallel_size=2,
    )
    text = SimpleNamespace(
        model_type="deepseek_v41",
        expert_dtype="fp4",
        architectures=["DeepseekV41ForCausalLM"],
        num_hidden_layers=3 if small else 40,
        hidden_size=8 if small else 5120,
        vocab_size=16 if small else 129280,
        n_routed_experts=8 if small else 384,
        num_experts_per_tok=6,
        n_shared_experts=1,
        moe_intermediate_size=128 if small else 2304,
        hidden_act="silu",
        norm_topk_prob=True,
        scoring_func="sqrtsoftplus",
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        num_hash_layers=1,
        rope_parameters={"original_max_position_embeddings": 131072},
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        sliding_window=128,
        kv_source_layer_ids=[2, 8, 14, 20],
        engram_layer_ids=[1] if small else [1, 14],
    )
    config.model_config.hf_config = text
    config.model_config.hf_text_config = text
    config.model_config.enforce_eager = True
    config.cache_config = SimpleNamespace(swa_bounded_replay=True)
    config.model_config.multimodal_config = None
    config.model_config.model = "dummy"
    config.model_config.dtype = torch.bfloat16
    config.load_config = SimpleNamespace(load_format="dummy")
    config.kernel_config = SimpleNamespace(moe_backend="auto")
    config.lora_config = None
    config.compilation_config.max_cudagraph_capture_size = 0
    config.compilation_config.static_forward_context = {}
    config.quant_config = None
    config.engram_config = (
        SimpleNamespace(dp_shared_memory=True, offload_pool=BytesIO())
        if engram
        else None
    )
    config.scheduler_config = SimpleNamespace(
        max_num_seqs=1, max_num_batched_tokens=16384
    )
    return config


def replay_inputs(lengths, *, dummy=False, seq_lens=None):
    return SimpleNamespace(
        metadata_producer_stream=None,
        pcp_context=None,
        batch=SimpleNamespace(
            num_reqs=len(lengths),
            num_scheduled_tokens=np.asarray(lengths, dtype=np.int32),
            num_tokens_after_padding=sum(lengths),
            seq_lens_np=np.asarray(
                lengths if seq_lens is None else seq_lens, dtype=np.int32
            ),
            query_start_loc_np=np.array([0, *np.cumsum(lengths)], dtype=np.int32),
            is_prefilling_np=np.array([True] * len(lengths)),
            idx_mapping_np=np.arange(len(lengths)),
            is_dummy=dummy,
        ),
    )


def load_adapter(monkeypatch):
    def stub(name, **attributes):
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    stub(
        "vllm.config",
        VllmConfig=SimpleNamespace,
        ModelConfig=SimpleNamespace,
        CUDAGraphMode=GraphMode,
    )
    context = SimpleNamespace(input_ids=None, additional_kwargs={})
    stub(
        "vllm.forward_context",
        get_forward_context=lambda: context,
    )
    stub("afd_plugin.model_executor.models.npu.deepseek_v4", AFDDeepseekV4MoE=nn.Module)
    stub(
        "afd_plugin.model_executor.models.model_utils",
        AFDCausalLMHooks=type("AFDCausalLMHooks", (), {}),
        AFDModelHooks=type("AFDModelHooks", (), {}),
    )
    stub(
        "vllm.model_executor.layers", fused_moe=SimpleNamespace(FusedMoEFactory=object)
    )
    stub("vllm.model_executor.layers.linear", ReplicatedLinear=Linear)
    native = stub(
        "vllm_ascend.models.deepseek_v41.model",
        DeepseekV41DecoderLayer=NativeLayer,
        DeepseekV41Model=NativeModel,
        AscendDeepseekV41LLMForCausalLM=NativeCausalLM,
        DeepseekV41MLP=SharedMLP,
        DeepseekV41MoE=MoE,
        AscendEngram=Engram,
        normalize_deepseek_v41_config=lambda config: config,
        PPMissingLayer=nn.Identity,
        RMSNorm=lambda size, eps: nn.LayerNorm(size, eps=eps),
        VocabParallelEmbedding=lambda vocab, hidden, **kw: nn.Embedding(vocab, hidden),
        make_layers=lambda count, factory, prefix: (
            0,
            count,
            nn.ModuleList(factory(prefix=f"{prefix}.{i}") for i in range(count)),
        ),
        current_platform=SimpleNamespace(device_type="npu"),
        get_pp_group=lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        is_forward_context_available=lambda: bool(context.additional_kwargs),
        is_pcp_enabled=lambda config: (
            config.parallel_config.prefill_context_parallel_size > 1
        ),
        supports_deepgemm_mega_mhc=lambda: False,
        make_decoder_replay=lambda model, config: (
            None
            if (
                config.parallel_config.enable_dbo
                or config.parallel_config.ubatch_size > 1
            )
            else SimpleNamespace(window=model.config.sliding_window)
        ),
        _engram_enabled_for_runtime=lambda config, vllm_config: (
            vllm_config.engram_config is not None
        ),
        get_engram_dp_size=lambda: 1,
    )
    stub("vllm_ascend.models.deepseek_v41", model=native)
    # The host adapter has no NPU execution path. Fail if one is entered.
    stub("vllm_ascend.models.deepseek_v41.mega_mhc", mega_mhc_into=None)
    stub("vllm_ascend.third_party.deepgemm", load_deepgemm=None)
    stub("afd_plugin.v1.worker.dbo", maybe_apply_dbo_yield=None)
    stub(
        "afd_plugin.model_executor.ffn.remote",
        build_expert=lambda *a, **kw: nn.Identity(),
        _current_afd_metadata=None,
    )
    mega = load_host_module(
        monkeypatch, "afd_plugin.model_executor.models.npu.deepseek_v41.mega_moe"
    )
    adapter = load_host_module(
        monkeypatch, "afd_plugin.model_executor.models.npu.deepseek_v41.model"
    )

    return SimpleNamespace(adapter=adapter, native=native, mega=mega, context=context)


def load_replay(monkeypatch):
    def stub(name, **attributes):
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    stub("vllm.config", CUDAGraphMode=GraphMode)
    stub("vllm.v1.utils", CpuGpuBuffer=CpuGpuBuffer)
    stub("vllm_ascend.ascend_forward_context", get_mrv2_in_profile_run=lambda: False)
    stub(
        "vllm_ascend.models.deepseek_v41.decoder_replay_state",
        DecoderReplayInputs=SimpleNamespace,
        DecoderReplayState=ReplayState,
        _DecoderReplayPlan=SimpleNamespace,
    )
    stub(
        "vllm_ascend.models.deepseek_v41.engram.model_state",
        EngramModelState=NativeEngramState,
    )
    stub("vllm_ascend.worker.v2.model_states.default", AscendModelState=BaseModelState)
    return load_host_module(
        monkeypatch, "afd_plugin.model_executor.models.npu.deepseek_v41.state"
    )


def install_fp4_experts(monkeypatch, model, *, rank):
    quant = SimpleNamespace(W4A8MXFP="mxfp4")
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.quantization.quant_type",
        SimpleNamespace(QuantType=quant),
    )
    for layer in model.model.layers:
        moe = layer.mlp
        moe.ep_rank = moe.physical_expert_start = rank
        moe.n_local_physical_experts = 1
        tensor = torch.full((1, 2, 4), layer.layer_idx, dtype=torch.uint8)
        moe.experts.quant_type = quant.W4A8MXFP
        moe.experts.routed_experts = SimpleNamespace(
            moe_config=SimpleNamespace(
                moe_parallel_config=SimpleNamespace(enable_eplb=False)
            ),
            w13_weight=tensor.clone(),
            w2_weight=tensor.clone(),
            w13_weight_scale=tensor.clone(),
            w2_weight_scale=tensor.clone(),
        )
