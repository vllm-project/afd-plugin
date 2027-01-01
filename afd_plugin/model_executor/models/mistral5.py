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

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from transformers import PreTrainedConfig
from vllm.config import ModelConfig, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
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
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    sequence_parallel_chunk,
)
from vllm.models.mistral.common.layer_pattern import (
    blocks_of_sublayers,
    get_mistral5_layer_specs,
)
from vllm.models.mistral.mistral5.nvidia import model as native
from vllm.models.mistral.mistral5.nvidia import moe as native_moe
from vllm.models.mistral.mistral5.nvidia.wide_residual import (
    WideReadResult,
    wide_reads,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.torch_utils import direct_register_custom_op

from afd_plugin.config import DEEPEP_M2N_CONNECTORS, AFDConfig, parse_afd_config
from afd_plugin.connectors import AFDForwardContextMetadata
from afd_plugin.connectors.base import AFDRoutedExpertsConnector
from afd_plugin.model_executor.ffn.experts_shell import (
    AFDFFNExpertsModel,
    FFNExpertsSpec,
)
from afd_plugin.model_executor.ffn.remote import (
    FACTORY_SWAP_LOCK,
    _current_afd_metadata,
    _current_stage_idx,
    _send_attention_output,
    _stage_num_tokens,
    _unroute_tp_padding,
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

    total_tokens = _stage_num_tokens(afd_metadata, _current_stage_idx(afd_metadata))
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

    return topk_weights, _unroute_tp_padding(topk_ids, total_tokens)


def _shortcut_dispatch_impl(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> None:
    """Route Mistral 5's shortcut logits and dispatch latent rows to FFN."""
    runner = get_forward_context().no_compile_layers[layer_name]
    afd_metadata = _current_afd_metadata()
    topk_weights, topk_ids = _select_shortcut_topk(
        runner, routed_input, router_logits, afd_metadata=afd_metadata
    )
    _send_attention_output(
        afd_metadata,
        routed_input,
        layer_idx=runner.layer_id,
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
    afd_metadata = _current_afd_metadata()
    return afd_metadata.connector.recv_ffn_output(
        ref_tensor=routed_input,
        ubatch_idx=_current_stage_idx(afd_metadata),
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


@contextmanager
def _build_with(module: ModuleType, **replacements: Any) -> Iterator[None]:
    """Replace names in a vLLM module while the ``with`` block builds an AFD
    model from it, so vLLM's own constructors build AFD's classes. A lock is
    held until vLLM's names are restored, also on error.
    """
    with FACTORY_SWAP_LOCK:
        originals = {name: getattr(module, name) for name in replacements}
        for name, value in replacements.items():
            setattr(module, name, value)
        try:
            yield
        finally:
            for name, value in originals.items():
                setattr(module, name, value)


class AFDMistralLatentMoE(native_moe.MistralLatentMoE):
    """Shortcut latent MoE split in two: ``dispatch`` sends the routed experts'
    input to the FFN before the mixer, ``forward`` collects their output."""

    # Patch reason: the native block allocates local routed experts.
    # Patch functionality: build weightless remote experts instead, and hold the
    # fused gate and latent down-projection weight.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/moe.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    # Delegation exception: the rest of the block is vLLM's own constructor;
    # only its FusedMoEFactory call is redirected.
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        _register_shortcut_ops()

        def remote_experts(**moe_kwargs: Any) -> MoERunner:
            moe_kwargs.pop("quant_config", None)
            return build_expert(
                vllm_config,
                gate=None,
                model_computes_router_logits=True,
                **moe_kwargs,
            )

        with use_remote_experts_factory(native_moe, remote_experts):
            super().__init__(
                vllm_config=vllm_config,
                config=config,
                prefix=prefix,
                reduce_results=reduce_results,
                has_shortcut=has_shortcut,
                uses_wide_residual=uses_wide_residual,
            )
        self.tp_size = get_tensor_model_parallel_world_size()
        self._fused_gate_out_features = 0
        self.register_buffer("_fused_gate_down_weight", None, persistent=False)

    def fuse_shortcut_projections(self) -> bool:
        """Fuse ``gate`` and ``routed_expert_down_proj`` into one N-concat weight.

        Both projections are unquantized ``ReplicatedLinear`` layers reading the
        exact same pre-mixer shortcut tensor. Concatenating their weights along
        dim 0 and aliasing each parameter's storage back into the fused tensor
        halves shortcut input reads and GEMM launches at zero extra VRAM while
        keeping ``gate`` and ``routed_expert_down_proj`` weights live for
        in-place reloads.
        """
        gate = self.gate
        down_proj = self.routed_expert_down_proj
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
        router_logits, _ = self.gate(shortcut)
        routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        return router_logits, routed_input

    def dispatch(
        self,
        shortcut: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        """Route the shortcut rows, send them to the FFN and return them."""
        if self.tp_size > 1:
            same = down_proj_input is shortcut
            shortcut = sequence_parallel_chunk(shortcut)
            down_proj_input = (
                shortcut if same else sequence_parallel_chunk(down_proj_input)
            )
        router_logits, routed_input = self._compute_shortcut_projections(
            shortcut, down_proj_input
        )
        torch.ops.vllm.afd_mistral5_shortcut_dispatch(
            routed_input, router_logits, self.experts.layer_name
        )
        return routed_input

    # Patch reason: the native block routes and runs the experts here, after the
    # mixer.
    # Patch functionality: ``dispatch`` has already sent the tokens, so run the
    # shared experts, then collect the FFN's latent output and project it up.
    # At Attention TP > 1 each rank collects its own token slice, so gather the
    # slices and drop the padding rows.
    # Signature: matches upstream. ``router_input`` is the tensor ``dispatch``
    # returned; ``down_proj_input`` is not read.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/moe.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gather_routed: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The decoder layer rejects the sequence-parallel residual, the only
        # caller of these two.
        assert scatter is None and gather_routed is None
        # ### PATCH START: collect the remote experts after the shared experts.
        shared_output = self.shared_experts(ffn_input)
        routed_latent = torch.ops.vllm.afd_mistral5_shortcut_combine(
            router_input, shared_output, self.experts.layer_name
        )
        if self.tp_size > 1:
            routed_latent = tensor_model_parallel_all_gather(routed_latent, 0)[
                : shared_output.shape[0]
            ]
        # ### PATCH END: collect the remote experts after the shared experts.
        routed_output = self.routed_expert_norm(routed_latent)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        return routed_output, shared_output


class AFDMistral5DecoderLayer(native.Mistral5DecoderLayer):
    """vLLM's decoder block, with the routed experts dispatched before the mixer."""

    # Patch reason: the native block runs the MoE after the mixer, which leaves
    # the FFN idle while the mixer and the shared experts run.
    # Patch functionality: send the routed experts' input to the FFN first, then
    # run the native block, whose MoE collects the result. Reject the
    # sequence-parallel residual, which AFD does not build.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    # Delegation exception: the native block gives ``block_input[1]`` only to
    # ``mlp``, so it can carry the dispatched tensor there. The unit test
    # test_native_decoder_layer_gives_the_shortcut_only_to_the_moe_block fails
    # when vLLM changes that.
    def forward(
        self,
        positions: torch.Tensor,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None = None,
        *,
        sp_residual: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...] | None]:
        if sp_residual:
            raise RuntimeError(
                "AFD Mistral 5 does not support sequence-parallel wide residual"
            )
        if isinstance(self.mlp, AFDMistralLatentMoE):
            if block_input is None:
                _, block_input = wide_reads(residual_streams, self.input_reads())
            shortcut, down_proj_input = block_input[1]
            assert shortcut is not None
            routed_input = self.mlp.dispatch(shortcut, down_proj_input)
            block_input = (block_input[0], (routed_input, routed_input))
        return super().forward(positions, residual_streams, block_input)


class AFDMistral5Model(AFDModelHooks, native.Mistral5Model):
    """vLLM's decoder trunk, built from AFD decoder blocks."""

    # Patch reason: the native trunk names its block classes directly, and
    # enables the SM100 sequence-parallel residual for some TP layouts.
    # Patch functionality: build AFD's blocks and leave that residual off,
    # because AFD splits the routed tokens across TP ranks itself.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    # Delegation exception: a copy of this constructor missed an upstream change
    # once and broke Attention TP2 on Blackwell, so only the names it builds from
    # are replaced. Remove when vLLM lets a subclass choose its block classes.
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        with _build_with(
            native,
            Mistral5DecoderLayer=AFDMistral5DecoderLayer,
            MistralLatentMoE=AFDMistralLatentMoE,
            make_sp_residual=lambda *_: None,
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            idx
            for idx in range(self.start_layer, self.end_layer)
            if self.layer_specs[idx].is_moe
        )

    def fuse_shortcut_projections(self) -> int:
        """Fuse gate and latent down-proj weights on every local MoE block."""
        blocks = (self.layers[idx].mlp for idx in self.get_experts_layer_indices())
        return sum(
            isinstance(mlp, AFDMistralLatentMoE) and mlp.fuse_shortcut_projections()
            for mlp in blocks
        )


class AFDMistral5ForCausalLM(AFDCausalLMHooks, native.Mistral5ForCausalLM):
    """Mistral 5 text CausalLM whose routed experts execute on the FFN role."""

    # Patch reason: the native model names its trunk class directly.
    # Patch functionality: check the AFD configuration and build AFD's trunk.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    # Delegation exception: as for AFDMistral5Model.
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        _validate_supported_config(vllm_config, afd_config)
        with _build_with(native, Mistral5Model=AFDMistral5Model):
            super().__init__(vllm_config=vllm_config, prefix=prefix)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Whether vLLM can skip this checkpoint tensor on the Attention role."""
        mapped = _map_checkpoint_weight_name(
            name, _sublayer_blocks_for_config(self.config)
        )
        return mapped is None or _is_mapped_routed_expert_weight(mapped)

    # Patch reason: the FFN role owns the routed experts, and vLLM's loader
    # rejects weights without a parameter.
    # Patch functionality: skip those weights, load the rest with vLLM's loader,
    # then fuse the shortcut projections.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM, vllm/models/mistral/mistral5/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94 with the mistral5 backport
    # Delegation exception: name mapping and loading stay in vLLM.
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(
            (name, tensor)
            for name, tensor in weights
            if not self.is_unused_checkpoint_weight(name)
        )
        cast(AFDMistral5Model, self.model).fuse_shortcut_projections()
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
