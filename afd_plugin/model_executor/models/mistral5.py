# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Mistral 5 Shortcut Latent MoE AFD adapter for CUDA over DeepEP M2N.

Mistral 5 computes each MoE layer's router and latent down-projection directly
from the pre-mixer wide-residual shortcut, so routed experts are independent of
the layer's mixer (GDP linear attention or DSA sparse MQA) and shared expert.

On the Attention role, each MoE decoder layer launches DeepEP M2N dispatch for
the latent tokens *before* the mixer, executes the mixer and shared expert on
the compute stream while FFN ranks run the routed experts in parallel, and then
collects the combined latent output before applying ``routed_expert_norm`` and
``routed_expert_up_proj``. This overlaps Attention and routed MoE natively
without DBO/microbatching.

On the FFN role, ``AFDMistral5RoutedExperts`` constructs only the MoE layers'
latent routed experts (``hidden_size=moe_latent_size``, clamped squared-ReLU,
packed MXFP4 or unquantized) and maps consolidated sublayer checkpoint paths to
decoder block indices while skipping all non-expert tensors.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from transformers import PreTrainedConfig
from vllm.config import ModelConfig, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
)
from vllm.models.mistral.common.layer_pattern import (
    Mistral5LayerSpec,
    blocks_of_sublayers,
    get_mistral5_layer_specs,
)
from vllm.models.mistral.mistral5.nvidia import model as native
from vllm.models.mistral.mistral5.nvidia import moe as native_moe
from vllm.models.mistral.mistral5.nvidia.all_reduce_wide_residual import (
    is_fused_allreduce_wide_residual_enabled,
    warmup_fused_allreduce_wide_residual,
)
from vllm.models.mistral.mistral5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    WideResidualReadout,
    wide_reads,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.torch_utils import direct_register_custom_op

from afd_plugin.config import DEEPEP_M2N_CONNECTORS, AFDConfig, parse_afd_config
from afd_plugin.connectors import (
    AFDForwardContextMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
)
from afd_plugin.connectors.base import AFDRoutedExpertsConnector
from afd_plugin.forward_context import get_afd_metadata_from_forward_context
from afd_plugin.model_executor.ffn.experts_shell import (
    AFDFFNExpertsModel,
    FFNExpertsSpec,
)
from afd_plugin.model_executor.ffn.remote import (
    UNROUTED_EXPERT_ID,
    build_expert,
    use_remote_experts_factory,
)
from afd_plugin.model_executor.models._weight_utils import layer_weight_path
from afd_plugin.model_executor.models.model_utils import (
    AFDCausalLMHooks,
    AFDModelHooks,
    reject_unsupported_features,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

EXPERTS_STAGE = "mlp"
_SHORTCUT_DISPATCH_OP = "afd_mistral5_shortcut_dispatch"
_SHORTCUT_COMBINE_OP = "afd_mistral5_shortcut_combine"
_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "vision_language_projection.",
)


def _is_moe_layer(config: PreTrainedConfig, layer_idx: int) -> bool:
    """Return whether decoder block ``layer_idx`` has a Mistral 5 MoE FFN."""
    return get_mistral5_layer_specs(config)[layer_idx].is_moe


def _validate_supported_config(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Reject Mistral 5 modes outside the validated CUDA DeepEP M2N scope."""
    if not current_platform.is_cuda():
        raise RuntimeError("AFD Mistral 5 currently supports CUDA only")
    if afd_config.connector not in DEEPEP_M2N_CONNECTORS:
        raise RuntimeError(
            f"AFD Mistral 5 requires {' or '.join(DEEPEP_M2N_CONNECTORS)}"
        )
    if not afd_config.compute_gate_on_attention:
        raise RuntimeError("AFD Mistral 5 requires compute_gate_on_attention=true")
    parallel_config = vllm_config.parallel_config
    if parallel_config.enable_dbo or parallel_config.use_ubatching:
        raise RuntimeError(
            "AFD Mistral 5 does not support DBO/ubatching; "
            "Shortcut Latent MoE overlaps Attention and routed experts natively"
        )
    text_config = vllm_config.model_config.hf_text_config
    layer_specs = get_mistral5_layer_specs(text_config)
    if not any(spec.is_moe for spec in layer_specs):
        raise RuntimeError("AFD Mistral 5 requires at least one MoE layer")
    if getattr(text_config, "moe_latent_size", None) is None:
        raise RuntimeError("AFD Mistral 5 requires moe_latent_size")
    reject_unsupported_features(
        vllm_config, "Mistral 5", "speculative decoding", "LoRA"
    )


def _validate_text_only(model_config: ModelConfig) -> None:
    """Reject multimodal Mistral 5 execution before constructing vision modules."""
    multimodal_config = model_config.multimodal_config
    if multimodal_config is None or multimodal_config.language_model_only is not True:
        raise RuntimeError(
            "AFD Mistral 5 currently supports text-only execution only; "
            "pass --language-model-only"
        )


def _sublayer_blocks_for_config(config: PreTrainedConfig) -> tuple[int, ...] | None:
    """Return the sublayer-to-block map for consolidated Mistral 5 checkpoints."""
    pattern = getattr(config, "hybrid_layer_pattern", None)
    if pattern is None:
        return None
    return tuple(blocks_of_sublayers(pattern))


def _map_checkpoint_weight_name(
    raw_name: str,
    sublayer_blocks: Sequence[int] | None,
) -> str | None:
    """Map a raw consolidated or vLLM-native Mistral 5 checkpoint key."""
    if raw_name.startswith("mm_embeddings."):
        raw_name = raw_name.removeprefix("mm_embeddings.")
    if raw_name.startswith("language_model."):
        raw_name = raw_name.removeprefix("language_model.")
    if (
        raw_name.startswith("mtp_")
        or raw_name.startswith(_VISION_PREFIXES)
        or ".image_tokens_fake_quantizer" in raw_name
    ):
        return None
    if sublayer_blocks is not None:
        return native.map_mistral5_weight_name(raw_name, sublayer_blocks)
    return raw_name


def _is_mapped_routed_expert_weight(mapped_name: str) -> bool:
    """Whether a mapped ``Mistral5ForCausalLM`` weight belongs to routed experts."""
    if not mapped_name.startswith("model.layers."):
        return False
    layer_path = layer_weight_path(mapped_name)
    if layer_path is None:
        return False
    _layer_idx, stage, remainder = layer_path
    return stage == EXPERTS_STAGE and bool(remainder) and remainder[0] == "experts"


def _require_afd_metadata() -> AFDForwardContextMetadata:
    afd_metadata = get_afd_metadata_from_forward_context()
    if afd_metadata is None:
        raise RuntimeError("Mistral 5 remote MoE requires AFD forward metadata")
    return afd_metadata


def _stage_total_tokens(afd_metadata: AFDForwardContextMetadata, stage_idx: int) -> int:
    tokens_lens = afd_metadata.tokens_lens
    return int(tokens_lens[0] if len(tokens_lens) == 1 else tokens_lens[stage_idx])


def _sigmoid_bias_topk_dtype(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_space: native_moe.RouterBiasSpace,
    *,
    topk_indices_dtype: torch.dtype,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Mistral 5's Triton top-k kernel directly into ``topk_indices_dtype``."""
    num_tokens, num_experts = logits.shape
    assert bias.shape == (num_experts,), f"{bias.shape=} for {num_experts=}"
    assert logits.dtype == bias.dtype == torch.float32, (
        f"Expected float32 router logits and bias, got {logits.dtype=}, {bias.dtype=}"
    )
    assert 0 < topk <= num_experts, f"{topk=} for {num_experts=}"
    assert logits.stride(1) == 1 and bias.is_contiguous()
    if bias_space not in ("logit", "score"):
        raise ValueError(f"Unsupported Mistral 5 router bias_space: {bias_space!r}")
    topk_weights = torch.empty(
        num_tokens, topk, dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty(
        num_tokens, topk, dtype=topk_indices_dtype, device=logits.device
    )
    if num_tokens > 0:
        bitonic, num_warps = (True, 4) if num_tokens <= 256 else (False, 1)
        native_moe._sigmoid_bias_topk_kernel[(num_tokens,)](
            logits,
            bias,
            topk_weights,
            topk_ids,
            is_padding,
            logits.stride(0),
            routed_scale,
            NUM_EXPERTS=num_experts,
            TOPK=topk,
            BIAS_ON_LOGITS=(bias_space == "logit"),
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_K=max(triton.next_power_of_2(topk), 2),
            BITONIC=bitonic,
            HAS_PADDING=is_padding is not None,
            num_warps=num_warps,
        )
    return topk_weights, topk_ids


def _select_experts_with_dtype(
    runner: MoERunner,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    topk_indices_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select Mistral 5 experts, emitting ``topk_indices_dtype`` without casting."""
    if (
        topk_indices_dtype is not None
        and topk_indices_dtype != torch.int32
        and router_logits.is_cuda
        and isinstance(runner.router, CustomRoutingRouter)
        and isinstance(runner.router.custom_routing_function, partial)
        and runner.router.custom_routing_function.func
        is native_moe.sigmoid_bias_routing
    ):
        kw = runner.router.custom_routing_function.keywords
        router_biases = kw.get("router_biases")
        if router_biases is not None:
            return _sigmoid_bias_topk_dtype(
                router_logits,
                router_biases,
                runner.router.top_k,
                kw["routed_scale"],
                kw["bias_space"],
                topk_indices_dtype=topk_indices_dtype,
                is_padding=get_moe_padding_mask(router_logits.shape[0]),
            )
    return runner.router.select_experts(
        hidden_states=routed_input,
        router_logits=router_logits,
        topk_indices_dtype=topk_indices_dtype,
    )


def _select_shortcut_topk(
    runner: MoERunner,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    afd_metadata: AFDForwardContextMetadata,
    stage_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select Mistral 5 top-k weights/ids, handling TP padding masks cleanly."""
    tp_size = get_tensor_model_parallel_world_size()
    connector = afd_metadata.connector
    connector_dtype = (
        connector.topk_idx_dtype
        if isinstance(connector, AFDRoutedExpertsConnector)
        else None
    )
    topk_indices_dtype = connector_dtype or runner._quant_method.topk_indices_dtype
    if tp_size <= 1:
        return _select_experts_with_dtype(
            runner, routed_input, router_logits, topk_indices_dtype
        )

    total_tokens = _stage_total_tokens(afd_metadata, stage_idx)
    local_tokens = routed_input.shape[0]
    tp_rank = get_tensor_model_parallel_rank()
    forward_context = get_forward_context()
    raw_padding = get_moe_padding_mask(total_tokens)
    if raw_padding is not None:
        padded_mask = torch.ones(
            local_tokens * tp_size,
            dtype=raw_padding.dtype,
            device=raw_padding.device,
        )
        padded_mask[:total_tokens] = raw_padding
        local_padding = padded_mask[
            tp_rank * local_tokens : (tp_rank + 1) * local_tokens
        ]
        original_padding = forward_context.is_padding
        forward_context.is_padding = local_padding
        try:
            topk_weights, topk_ids = _select_experts_with_dtype(
                runner, routed_input, router_logits, topk_indices_dtype
            )
        finally:
            forward_context.is_padding = original_padding
    else:
        topk_weights, topk_ids = _select_experts_with_dtype(
            runner, routed_input, router_logits, topk_indices_dtype
        )

    token_index = tp_rank * local_tokens + torch.arange(
        local_tokens, device=topk_ids.device
    )
    tp_padding = (token_index >= total_tokens).unsqueeze(1)
    topk_ids = topk_ids.masked_fill(tp_padding, UNROUTED_EXPERT_ID)
    topk_weights = topk_weights.masked_fill(tp_padding, 0.0)
    return topk_weights, topk_ids


def _shortcut_dispatch_impl(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> None:
    """Route Mistral 5's shortcut logits and dispatch latent rows to FFN."""
    forward_context = get_forward_context()
    runner = forward_context.no_compile_layers[layer_name]
    afd_metadata = _require_afd_metadata()
    stage_idx = int(getattr(forward_context, "ubatch_idx", afd_metadata.stage_idx))
    afd_metadata.stage_idx = stage_idx
    topk_weights, topk_ids = _select_shortcut_topk(
        runner,
        routed_input,
        router_logits,
        afd_metadata=afd_metadata,
        stage_idx=stage_idx,
    )
    metadata = AFDTransferMetadata.create_attention_metadata(
        layer_idx=runner.layer_id,
        stage_idx=stage_idx,
        seq_len=int(routed_input.shape[0]),
    )
    afd_metadata.connector.send_attn_output(
        routed_input,
        AFDTransferContext(metadata=metadata),
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )


def _shortcut_dispatch_fake(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> None:
    del routed_input, router_logits, layer_name
    return None


def _shortcut_combine_impl(
    routed_input: torch.Tensor,
    overlap_anchor: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    """Collect the combined latent output after local Mixer and Shared Expert.

    ``overlap_anchor`` carries a data dependency on the layer's shared-expert
    output so ``torch.compile`` / Inductor never hoists combine ahead of Mixer
    or Shared Expert execution.
    """
    del overlap_anchor, layer_name
    forward_context = get_forward_context()
    afd_metadata = _require_afd_metadata()
    stage_idx = int(getattr(forward_context, "ubatch_idx", afd_metadata.stage_idx))
    return afd_metadata.connector.recv_ffn_output(
        ref_tensor=routed_input,
        ubatch_idx=stage_idx,
    )


def _shortcut_combine_fake(
    routed_input: torch.Tensor,
    overlap_anchor: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    del overlap_anchor, layer_name
    return torch.empty_like(routed_input)


def _register_shortcut_ops() -> None:
    """Register the opaque Shortcut dispatch and combine custom ops once."""
    if not hasattr(torch.ops.vllm, _SHORTCUT_DISPATCH_OP):
        direct_register_custom_op(
            op_name=_SHORTCUT_DISPATCH_OP,
            op_func=_shortcut_dispatch_impl,
            mutates_args=["routed_input"],
            fake_impl=_shortcut_dispatch_fake,
        )
    if not hasattr(torch.ops.vllm, _SHORTCUT_COMBINE_OP):
        direct_register_custom_op(
            op_name=_SHORTCUT_COMBINE_OP,
            op_func=_shortcut_combine_impl,
            fake_impl=_shortcut_combine_fake,
        )


class AFDMistral5DecoderLayer(native.Mistral5DecoderLayer):
    """Mistral 5 decoder block with overlapped remote Shortcut Latent MoE."""

    # Patch reason: native Mistral5DecoderLayer builds local MXFP4 routed
    # experts inside MistralLatentMoE.
    # Patch functionality: swap native_moe.FusedMoEFactory to build weightless
    # remote experts on the Attention role, register the Shortcut custom ops,
    # and record Attention TP size for latent slicing/gathering.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    # Delegation exception: native layer setup stays in super().__init__ while
    # scoping only the FusedMoEFactory swap to this thread.
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        spec: Mistral5LayerSpec,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor | None,
        fuse_wide_ar: bool,
        prefix: str,
    ) -> None:
        # ### PATCH START: build weightless remote routed experts on Attention.
        _register_shortcut_ops()
        self.tp_size = get_tensor_model_parallel_world_size()

        def remote_experts(**kwargs: Any) -> MoERunner:
            kwargs.pop("quant_config", None)
            return build_expert(
                vllm_config,
                gate=None,
                model_computes_router_logits=True,
                **kwargs,
            )

        with use_remote_experts_factory(native_moe, remote_experts):
            super().__init__(
                vllm_config=vllm_config,
                config=config,
                spec=spec,
                layer_idx=layer_idx,
                topk_indices_buffer=topk_indices_buffer,
                fuse_wide_ar=fuse_wide_ar,
                prefix=prefix,
            )
        self._fused_gate_out_features = 0
        self.register_buffer("_fused_gate_down_weight", None, persistent=False)
        # ### PATCH END: build weightless remote routed experts on Attention.

    def fuse_shortcut_projections(self) -> bool:
        """Fuse ``gate`` and ``routed_expert_down_proj`` into one N-concat weight.

        Both projections are unquantized ``ReplicatedLinear`` layers reading the
        exact same pre-mixer shortcut tensor. Concatenating their weights along
        dim 0 and aliasing each parameter's storage back into the fused tensor
        halves shortcut input reads and GEMM launches at zero extra VRAM while
        keeping ``gate`` and ``routed_expert_down_proj`` weights live for
        in-place reloads.
        """
        if not isinstance(self.mlp, native_moe.MistralLatentMoE):
            return False
        gate = self.mlp.gate
        down_proj = self.mlp.routed_expert_down_proj
        if not (
            isinstance(gate.quant_method, UnquantizedLinearMethod)
            and isinstance(down_proj.quant_method, UnquantizedLinearMethod)
            and gate.bias is None
            and down_proj.bias is None
            and gate.weight.dtype == down_proj.weight.dtype
            and gate.weight.device == down_proj.weight.device
            and gate.weight.shape[1] == down_proj.weight.shape[1]
        ):
            self._fused_gate_down_weight = None
            self._fused_gate_out_features = 0
            return False
        num_experts = int(gate.weight.shape[0])
        latent_size = int(down_proj.weight.shape[0])
        existing = self._fused_gate_down_weight
        if (
            existing is not None
            and existing.shape == (num_experts + latent_size, gate.weight.shape[1])
            and existing.dtype == gate.weight.dtype
            and existing.device == gate.weight.device
            and gate.weight.data.data_ptr() == existing.data_ptr()
            and down_proj.weight.data.data_ptr() == existing[num_experts:].data_ptr()
        ):
            self._fused_gate_out_features = num_experts
            return True
        fused = torch.cat((gate.weight.data, down_proj.weight.data), dim=0).contiguous()
        gate.weight.data = fused[:num_experts]
        down_proj.weight.data = fused[num_experts:]
        self._fused_gate_down_weight = fused
        self._fused_gate_out_features = num_experts
        return True

    def _compute_shortcut_projections(
        self,
        shortcut: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused_weight = self._fused_gate_down_weight
        if (
            fused_weight is not None
            and down_proj_input is shortcut
            and shortcut.dtype == fused_weight.dtype
        ):
            num_experts = self._fused_gate_out_features
            if shortcut.is_cuda and shortcut.dtype == torch.bfloat16:
                # Keep FP32 router logits directly from cuBLAS accumulation
                # (matching GateLinear Tier 6) while casting only the latent
                # slice back to BF16.
                fused_out = torch.mm(shortcut, fused_weight.T, out_dtype=torch.float32)
                router_logits = fused_out[:, :num_experts]
                routed_input = (
                    fused_out[:, num_experts:].to(shortcut.dtype).contiguous()
                )
            else:
                fused_out = torch.nn.functional.linear(shortcut, fused_weight)
                router_logits = fused_out[:, :num_experts].to(torch.float32)
                routed_input = fused_out[:, num_experts:].contiguous()
            return router_logits, routed_input
        assert isinstance(self.mlp, native_moe.MistralLatentMoE)
        router_logits, _ = self.mlp.gate(shortcut)
        routed_input, _ = self.mlp.routed_expert_down_proj(down_proj_input)
        return router_logits, routed_input

    # Patch reason: native Mistral5DecoderLayer executes MistralLatentMoE
    # sequentially after Mixer, leaving remote FFN experts idle during Mixer
    # and Shared Expert execution.
    # Patch functionality: for MoE blocks, compute router logits and latent
    # down-projection from block_input[1] and dispatch to FFN *before* Mixer,
    # run Mixer + Shared Expert on the compute stream, then combine the latent
    # FFN result and apply routed_expert_norm + routed_expert_up_proj. Supports
    # Attention TP > 1 via sequence_parallel_chunk + latent all-gather.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    def forward(
        self,
        positions: torch.Tensor,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None = None,
        *,
        sp_residual: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...] | None]:
        # ### PATCH START: reject SM100 SP wide-residual under AFD.
        if sp_residual:
            raise RuntimeError(
                "AFD Mistral 5 does not support sequence-parallel wide residual"
            )
        # ### PATCH END: reject SM100 SP wide-residual under AFD.
        num_tokens = positions.shape[-1]
        reduce_update = self.fuse_wide_ar

        if block_input is None:
            _, block_input = wide_reads(residual_streams, self.input_reads())

        # ### PATCH START: dispatch Shortcut routed experts before Mixer.
        shortcut_routed_input: torch.Tensor | None = None
        if isinstance(self.mlp, native_moe.MistralLatentMoE):
            shortcut_opt, down_proj_input = block_input[1]
            assert shortcut_opt is not None
            shortcut = shortcut_opt
            if self.tp_size > 1:
                shortcut = sequence_parallel_chunk(shortcut)
                down_proj_input = (
                    shortcut
                    if down_proj_input is shortcut_opt
                    else sequence_parallel_chunk(down_proj_input)
                )
            router_logits, shortcut_routed_input = self._compute_shortcut_projections(
                shortcut, down_proj_input
            )
            torch.ops.vllm.afd_mistral5_shortcut_dispatch(
                shortcut_routed_input,
                router_logits,
                self.mlp.experts.layer_name,
            )
        # ### PATCH END: dispatch Shortcut routed experts before Mixer.

        normed, linear_input = block_input[0]
        if isinstance(self.self_attn, MistralGDPAttention):
            assert normed is not None
            mixer_output = self.self_attn(
                positions, normed, qkv_gate_input=linear_input
            )
        else:
            mixer_output = self.self_attn(linear_input, normed_hidden_states=normed)

        connection = self.attention_wide_residual
        update = mixer_output
        extra_update: torch.Tensor | None = None
        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            ffn_w1 = (
                self.mlp.shared_experts.w1
                if isinstance(self.mlp, native_moe.MistralLatentMoE)
                else self.mlp.w1
            )
            ffn_read = WideRead(
                self.ffn_wide_residual,
                self.post_attention_layernorm,
                ffn_w1,
                store_normed=False,
            )
            residual_streams, (ffn_result,) = connection.write_and_read(
                residual_streams,
                update,
                None,
                (ffn_read,),
                reduce_update=reduce_update,
            )
            ffn_input: torch.Tensor | QuantizedActivation = ffn_result[1]
            connection = self.ffn_wide_residual
            if isinstance(self.mlp, native_moe.MistralLatentMoE):
                # ### PATCH START: overlap Shared Expert, then combine latent output.
                shared_output = self.mlp.shared_experts(ffn_input)
                assert shortcut_routed_input is not None
                routed_latent = torch.ops.vllm.afd_mistral5_shortcut_combine(
                    shortcut_routed_input,
                    shared_output,
                    self.mlp.experts.layer_name,
                )
                if self.tp_size > 1:
                    routed_latent = tensor_model_parallel_all_gather(routed_latent, 0)[
                        :num_tokens
                    ]
                routed_output = self.mlp.routed_expert_norm(routed_latent)
                routed_output, _ = self.mlp.routed_expert_up_proj(routed_output)
                # ### PATCH END: overlap Shared Expert, then combine latent output.
                if reduce_update:
                    update, extra_update = shared_output, routed_output
                else:
                    update, extra_update = routed_output, shared_output
            else:
                update = self.mlp(ffn_input)

        if self.next_wide_reads is None:
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            return connection.write(residual_streams, update), None
        return connection.write_and_read(
            residual_streams,
            update,
            extra_update,
            self.next_wide_reads(),
            reduce_update=reduce_update,
        )


@native.support_torch_compile
class AFDMistral5Model(AFDModelHooks, native.Mistral5Model):
    """Mistral 5 decoder trunk using overlapped AFD Shortcut decoder layers."""

    # Patch reason: native Mistral5Model hard-codes Mistral5DecoderLayer and
    # may enable SM100 sequence-parallel wide residual.
    # Patch functionality: construct AFDMistral5DecoderLayer for every block
    # and keep sp_residual disabled while preserving wide-residual write+read
    # fusion and native forward.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.layer_specs = get_mistral5_layer_specs(config)
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = bool(getattr(config, "residual_in_fp32", False))

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.topk_indices_buffer: torch.Tensor | None = None
        if any(spec.use_sparse for spec in self.layer_specs):
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.topk_indices_buffer = torch.empty(
                max_tokens,
                config.index_topk,
                dtype=torch.int32,
                device=current_platform.device_type,
            )

        parallel_config = vllm_config.parallel_config
        fuse_wide_ar = is_fused_allreduce_wide_residual_enabled(
            config.hidden_size,
            tp_size=parallel_config.tensor_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
        )
        if fuse_wide_ar:
            fuse_wide_ar = warmup_fused_allreduce_wide_residual(
                hidden_size=config.hidden_size,
                num_streams=self.num_residual_streams,
                stream_dtype=torch.float32
                if self.residual_in_fp32
                else vllm_config.model_config.dtype,
                has_mxfp8=getattr(vllm_config.quant_config, "mxfp8_linears", False),
            )

        # ### PATCH START: construct AFD Shortcut decoder layers.
        self.start_layer, self.end_layer, self.layers = make_layers(
            len(self.layer_specs),
            lambda prefix: AFDMistral5DecoderLayer(
                vllm_config=vllm_config,
                config=config,
                spec=self.layer_specs[int(prefix.rsplit(".", 1)[-1])],
                layer_idx=int(prefix.rsplit(".", 1)[-1]),
                topk_indices_buffer=self.topk_indices_buffer,
                fuse_wide_ar=fuse_wide_ar,
                prefix=prefix,
            ),
            prefix=maybe_prefix(prefix, "layers"),
        )
        # ### PATCH END: construct AFD Shortcut decoder layers.

        if get_pp_group().is_last_rank:
            self.wide_residual_readout = WideResidualReadout(self.num_residual_streams)
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.wide_residual_readout = PPMissingLayer()
            self.norm = PPMissingLayer()

        for idx in range(self.start_layer, self.end_layer - 1):
            cur_layer = cast(AFDMistral5DecoderLayer, self.layers[idx])
            next_layer = cast(AFDMistral5DecoderLayer, self.layers[idx + 1])
            cur_layer.next_wide_reads = next_layer.input_reads
        if get_pp_group().is_last_rank and self.end_layer > self.start_layer:
            last_layer = cast(AFDMistral5DecoderLayer, self.layers[self.end_layer - 1])
            last_layer.next_wide_reads = lambda: (
                WideRead(self.wide_residual_readout, self.norm),
            )

        # ### PATCH START: keep SM100 SP wide-residual disabled under AFD.
        self.sp_residual = None
        # ### PATCH END: keep SM100 SP wide-residual disabled under AFD.

        self.make_empty_intermediate_tensors = (
            native._make_empty_wide_residual_intermediate_tensors_factory(
                config.hidden_size,
                self.num_residual_streams,
                self.residual_in_fp32,
            )
        )

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            idx
            for idx in range(self.start_layer, self.end_layer)
            if self.layer_specs[idx].is_moe
        )

    def fuse_shortcut_projections(self) -> int:
        """Fuse gate and latent down-proj weights on every local MoE block."""
        fused_count = 0
        for idx in range(self.start_layer, self.end_layer):
            layer = self.layers[idx]
            if isinstance(layer, AFDMistral5DecoderLayer) and (
                layer.fuse_shortcut_projections()
            ):
                fused_count += 1
        return fused_count


class AFDMistral5ForCausalLM(AFDCausalLMHooks, native.Mistral5ForCausalLM):
    """Mistral 5 text CausalLM whose routed experts execute on the FFN role."""

    # Patch reason: native Mistral5ForCausalLM hard-codes Mistral5Model.
    # Patch functionality: validate the AFD Mistral 5 contract and build
    # AFDMistral5Model while keeping native logits, state, and metadata logic.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # ### PATCH START: validate AFD Mistral 5 config before construction.
        afd_config = parse_afd_config(vllm_config, validate=False)
        _validate_supported_config(vllm_config, afd_config)
        # ### PATCH END: validate AFD Mistral 5 config before construction.
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        # ### PATCH START: construct AFD Mistral 5 model trunk.
        self.model = AFDMistral5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # ### PATCH END: construct AFD Mistral 5 model trunk.
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            self.logits_processor = LogitsProcessor(
                config.vocab_size,
                soft_cap=getattr(config, "softmax_tanh_gating", None),
            )
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self._init_moe_metadata()

    def _map_attention_weight_name(self, raw_name: str) -> str | None:
        sublayer_blocks = _sublayer_blocks_for_config(self.config)
        mapped = _map_checkpoint_weight_name(raw_name, sublayer_blocks)
        if mapped is None or _is_mapped_routed_expert_weight(mapped):
            return None
        return mapped

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Whether vLLM can skip this checkpoint tensor on the Attention role."""
        return self._map_attention_weight_name(name) is None

    # Patch reason: native _prepare_weights forwards routed-expert weights to
    # local experts, which hold no parameters on the Attention role.
    # Patch functionality: drop mapped .mlp.experts.* weights (and vision/MTP
    # weights) before on-the-fly MXFP8 conversion and AutoWeightsLoader.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    def _prepare_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        # ### PATCH START: drop routed-expert weights on the Attention role.
        sublayer_blocks = _sublayer_blocks_for_config(self.config)

        def map_attention_weight(raw_name: str) -> str | None:
            mapped = _map_checkpoint_weight_name(raw_name, sublayer_blocks)
            if mapped is None or _is_mapped_routed_expert_weight(mapped):
                return None
            return mapped

        return native.prepare_mistral5_weights(
            self,
            self.packed_modules_mapping,
            weights,
            map_attention_weight,
        )
        # ### PATCH END: drop routed-expert weights on the Attention role.

    # Patch reason: fusing gate and routed_expert_down_proj weights after
    # checkpoint loading eliminates one shortcut GEMM launch per MoE layer.
    # Patch functionality: run upstream AutoWeightsLoader load and then fuse
    # shortcut projections in place on every local MoE decoder layer.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(
            self._prepare_weights(weights),
            mapper=self._packed_weights_mapper(),
        )
        # ### PATCH START: fuse gate + routed_expert_down_proj after loading.
        cast(AFDMistral5Model, self.model).fuse_shortcut_projections()
        # ### PATCH END: fuse gate + routed_expert_down_proj after loading.
        return loaded


class AFDMistral5ForConditionalGeneration(
    AFDCausalLMHooks,
    native.Mistral5ForConditionalGeneration,
):
    """Text-only AFD wrapper around Mistral 5's Pixtral checkpoint class."""

    language_model: AFDMistral5ForCausalLM

    # Patch reason: PixtralForConditionalGeneration resolves self.language_model
    # from config.text_config.architectures, which names native
    # Mistral5ForCausalLM rather than AFDMistral5ForCausalLM.
    # Patch functionality: enforce text-only --language-model-only execution
    # and temporarily direct text_config.architectures to AFDMistral5ForCausalLM
    # during super().__init__, restoring it in finally.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    # Delegation exception: Pixtral tower staging and projector setup stay in
    # super().__init__; only language-model resolution is redirected.
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # ### PATCH START: enforce text-only mode and construct AFD text model.
        afd_config = parse_afd_config(vllm_config, validate=False)
        _validate_supported_config(vllm_config, afd_config)
        _validate_text_only(vllm_config.model_config)
        text_config = vllm_config.model_config.hf_config.text_config
        had_architectures = hasattr(text_config, "architectures")
        original_architectures = getattr(text_config, "architectures", None)
        text_config.architectures = ["AFDMistral5ForCausalLM"]
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            if had_architectures:
                text_config.architectures = original_architectures
            else:
                del text_config.architectures
        # ### PATCH END: enforce text-only mode and construct AFD text model.

    def afd_inner_model(self) -> AFDModelHooks:
        return self.language_model.afd_inner_model()

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Whether vLLM can skip this checkpoint tensor on text-only Attention."""
        return self.language_model.is_unused_checkpoint_weight(name)

    # Patch reason: PixtralForConditionalGeneration.load_weights may load nested
    # language_model parameters without re-entering AFDMistral5ForCausalLM's
    # load_weights hook depending on checkpoint key routing.
    # Patch functionality: delegate loading to upstream and ensure shortcut
    # gate + down_proj weights are fused on the wrapped AFD text model.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    # Delegation exception: vision weight mapping and Pixtral AutoWeightsLoader
    # routing stay in super().load_weights; only the post-load fusion is added.
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        # ### PATCH START: ensure shortcut projections are fused after load.
        cast(AFDMistral5Model, self.language_model.model).fuse_shortcut_projections()
        # ### PATCH END: ensure shortcut projections are fused after load.
        return loaded


class _Mistral5ExpertsBlock(nn.Module):
    """Sparse FFN slot holding only Mistral 5's latent routed experts."""

    def __init__(self, experts: nn.Module) -> None:
        super().__init__()
        self.experts = experts


def _build_experts(vllm_config: VllmConfig, _layer_idx: int, prefix: str) -> nn.Module:
    """Build Mistral 5's latent routed experts for one FFN MoE layer."""
    config = vllm_config.model_config.hf_text_config
    experts = fused_moe.FusedMoEFactory(
        num_experts=config.n_routed_experts,
        top_k=config.num_experts_per_tok,
        hidden_size=config.moe_latent_size,
        intermediate_size=config.moe_intermediate_size,
        renormalize=getattr(config, "norm_topk_prob", True),
        quant_config=vllm_config.quant_config,
        prefix=f"{prefix}.experts",
        scoring_func=getattr(config, "scoring_func", "sigmoid"),
        routed_scaling_factor=getattr(config, "routed_scaling_factor", 1.0),
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
        activation_clamped_relu2_limit=config.activation_tanh_clamp_scale,
        ckpt_names=("w1", "w2", None),
        routed_scale_mode=RoutedScaleMode.ROUTER,
        router_logits_dtype=torch.float32,
        reduce_results=True,
    )
    return _Mistral5ExpertsBlock(experts)


class AFDMistral5RoutedExperts(AFDFFNExpertsModel):
    """FFN-only Mistral 5 model shell for the DeepEP M2N connector."""

    experts_spec = FFNExpertsSpec[PreTrainedConfig](
        ffn_submodule=EXPERTS_STAGE,
        is_moe_layer=_is_moe_layer,
        build_sparse_block=_build_experts,
        is_routed_expert_weight=_is_mapped_routed_expert_weight,
        validate=_validate_supported_config,
    )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        spec: FFNExpertsSpec[Any] | None = None,
    ) -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix, spec=spec)
        self._sublayer_blocks = _sublayer_blocks_for_config(
            vllm_config.model_config.hf_text_config
        )

    def _map_routed_weight_name(self, name: str) -> str | None:
        mapped = _map_checkpoint_weight_name(name, self._sublayer_blocks)
        if mapped is None or not _is_mapped_routed_expert_weight(mapped):
            return None
        layer_path = layer_weight_path(mapped)
        if layer_path is None or layer_path[0] not in self._moe_layer_index_set:
            return None
        return mapped

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Whether vLLM can skip this consolidated Mistral 5 checkpoint tensor."""
        return self._map_routed_weight_name(name) is None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Map consolidated sublayer paths and load only routed expert tensors."""

        def routed_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for raw_name, tensor in weights:
                mapped_name = self._map_routed_weight_name(raw_name)
                if mapped_name is not None:
                    yield mapped_name, tensor

        loader = AutoWeightsLoader(self)
        return loader.load_weights(routed_weights())


__all__ = [
    "AFDMistral5DecoderLayer",
    "AFDMistral5ForCausalLM",
    "AFDMistral5ForConditionalGeneration",
    "AFDMistral5Model",
    "AFDMistral5RoutedExperts",
]
