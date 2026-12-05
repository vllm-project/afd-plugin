# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Lightweight setup for native V4 attention and MoE tests."""

from types import SimpleNamespace

import torch
from torch import nn
from vllm import forward_context
from vllm.config import set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.forward_context import ForwardContext, set_forward_context
from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.v1.worker import workspace

from afd_plugin.config import AFD_ASYNC_GPU_CONNECTOR
from afd_plugin.model_executor.ffn import remote
from afd_plugin.model_executor.models import deepseek_v4 as adapter
from tests.unit.fakes.vllm_config import attention_moe_vllm_config

V4_PROXY_HIDDEN_SIZE = 8


class _FakeAttention(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()


def build_attention_moe_layer(
    monkeypatch, layer_idx: int, *, connector="P2pNcclAFDConnector"
):
    """An Attention-role decoder layer around vLLM's real ``DeepseekV4MoE``."""
    hf_config = SimpleNamespace(
        hidden_size=V4_PROXY_HIDDEN_SIZE,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        n_shared_experts=1,
        vocab_size=32,
        hidden_act="silu",
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        topk_method="noaux_tc",
        swiglu_limit=10.0,
        norm_topk_prob=True,
        mlp_layer_types=["hash_moe", "moe"],
        rms_norm_eps=1e-6,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        hc_eps=1e-6,
    )
    config = attention_moe_vllm_config(
        connector=connector,
        compute_gate_on_attention=connector == AFD_ASYNC_GPU_CONNECTOR,
        hf_config=hf_config,
    )
    native = adapter.native
    monkeypatch.setattr(remote, "current_platform", SimpleNamespace(device_type="cuda"))
    # The native block builds its gate and shared experts before AFD drops them.
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(
        native, "get_ep_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(
        native,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(native, "_select_dsv4_attn_cls", lambda _config: _FakeAttention)
    monkeypatch.setattr(adapter, "afd_v4_attention_cls", lambda attn_cls: attn_cls)
    with set_current_vllm_config(config):
        return adapter.AFDDeepseekV4DecoderLayer(
            config, prefix=f"model.layers.{layer_idx}"
        )


def afd_stage_context(*, tokens: int | None, stages: int) -> ForwardContext:
    """Forward context for one AFD stage; ``tokens=None`` omits AFD metadata."""
    metadata = (
        None
        if tokens is None
        else SimpleNamespace(num_stages=stages, tokens_unpadded_lens=[tokens])
    )
    return ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={"afd_metadata": metadata},
        is_padding=torch.ones(4, dtype=torch.bool),
    )


class FailingFlashAttention(DeepseekV4FlashMLAAttention):
    def forward_mqa(self, q, kv, positions, output):
        raise self.failure


def profile_attention(compress_ratio, error=None):
    cls = FailingFlashAttention if error is not None else DeepseekV4FlashMLAAttention
    attention = object.__new__(cls)
    nn.Module.__init__(attention)
    attention.compress_ratio = compress_ratio
    attention.max_model_len = 4096
    attention.max_num_batched_tokens = 1024
    attention.window_size = 128
    attention.max_image_tokens = 0
    attention.head_dim = 512
    attention.padded_heads = 64
    attention.attn_sink = nn.Parameter(torch.zeros(64), requires_grad=False)
    attention.topk_indices_buffer = (
        None if compress_ratio <= 1 else torch.empty((1, 512), dtype=torch.int32)
    )
    if error is not None:
        attention.failure = error
    return attention


class WorkspaceCase:
    def __init__(self, monkeypatch, *, error=None):
        monkeypatch.setattr(
            forward_context.current_platform,
            "set_additional_forward_context",
            lambda *args, **kwargs: {},
        )
        self.ubatch = 0
        self.manager = workspace.WorkspaceManager(torch.device("cpu"), 2, num_lanes=2)
        monkeypatch.setattr(workspace, "_manager", self.manager)
        monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: self.ubatch)
        monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
        self.config = SimpleNamespace(
            additional_config={},
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="deepseek_v4")
            ),
            parallel_config=SimpleNamespace(
                data_parallel_size=2,
                use_sequence_parallel_moe=False,
                is_moe_model=True,
                use_ubatching=True,
            ),
            compilation_config=SimpleNamespace(
                fast_moe_cold_start=False,
                static_forward_context={},
            ),
        )
        self.attention = [profile_attention(r) for r in (1, 4, 128)]
        if error is not None:
            self.attention = [profile_attention(4, error)]
        self.model = nn.ModuleList(self.attention)

    def request(self, ubatch, lane):
        self.ubatch = ubatch
        with workspace.use_workspace_lane(lane), set_forward_context(None, self.config):
            for attention in self.attention:
                q = torch.empty(
                    (1, attention.padded_heads, attention.head_dim),
                    dtype=torch.bfloat16,
                )
                attention.forward_mqa(
                    q,
                    q[:, 0, :],
                    torch.zeros(1, dtype=torch.int64),
                    torch.empty_like(q),
                )
            return self.manager.get_simultaneous(((1,), torch.uint8))[0]
