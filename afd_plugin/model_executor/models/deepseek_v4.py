# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA AFD wrapper for the NVIDIA DeepSeek-V4 implementation.

The split is placed immediately around each decoder FFN. Attention retains all
mHC residual-stream state and sends the normalized two-dimensional FFN
activation: with token-aligned input IDs over P2P, or with the top-k routes
over DeepEP M2N, where Attention also runs the gate and the shared experts.
The returned FFN activation is the sole FFN-to-Attention tensor.
"""

import threading
from collections.abc import Iterable
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.model_executor.layers import fused_moe
from vllm.models.deepseek_v4.nvidia import model as native

from afd_plugin.compat.patches.gpu_deepseek_v4_dbo import afd_v4_attention_cls
from afd_plugin.config import DEEPEP_M2N_CONNECTORS, AFDConfig, parse_afd_config
from afd_plugin.model_executor.ffn.remote import build_expert
from afd_plugin.model_executor.models._weight_utils import (
    ATTENTION_ROLE,
    BOTH_ROLES,
    FFN_ROLE,
    filter_role_weights,
    layer_weight_path,
)
from afd_plugin.model_executor.models.model_utils import reject_unsupported_features

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts


def _routes_on_attention(afd_config: AFDConfig) -> bool:
    """Whether the DeepEP M2N runner performs gate and top-k on Attention."""
    return afd_config.connector in DEEPEP_M2N_CONNECTORS


def _checkpoint_weight_roles(
    name: str,
    *,
    routes_on_attention: bool = False,
) -> frozenset[str]:
    """Classify a native DeepSeek-V4 checkpoint path by execution owner.

    With ``routes_on_attention`` the gate and the shared experts go to both
    roles: Attention runs them; FFN's native block needs them but never runs
    them.
    """
    if name in {
        "hc_head_fn",
        "hc_head_base",
        "hc_head_scale",
        "model.hc_head_fn",
        "model.hc_head_base",
        "model.hc_head_scale",
    }:
        return ATTENTION_ROLE
    layer_path = layer_weight_path(name)
    if layer_path is None:
        return BOTH_ROLES
    _, stage, remainder = layer_path
    if stage == "ffn":
        if (
            routes_on_attention
            and remainder
            and remainder[0] in ("gate", "shared_experts")
        ):
            return BOTH_ROLES
        return FFN_ROLE
    return ATTENTION_ROLE


# FusedMoEFactory arguments of the native block that build_expert() sets itself.
_BUILD_EXPERT_ARGS = (
    "quant_config",
    "enable_eplb",
    "num_redundant_experts",
    "is_sequence_parallel",
)
# Over P2P the Attention role also drops the gate, its routing tables and the
# shared experts, which the FFN role owns.
_FFN_OWNED_FACTORY_ARGS = (
    "gate",
    "shared_experts",
    "e_score_correction_bias",
    "hash_indices_table",
    "bias_vl",
    *_BUILD_EXPERT_ARGS,
)
# Serializes the FusedMoEFactory swap; reentrant, so a nested swap raises.
_FACTORY_SWAP_LOCK = threading.RLock()


class _FFNOwnedGate(nn.Module):
    """Stands in for the gate, which the FFN role owns: vLLM's
    ``DeepseekV4MoE.forward`` reads these two attributes before it calls the
    experts. The FFN role waits for the token IDs of every layer, so a set
    ``tid2eid`` keeps vLLM's own check: a call without ``input_ids`` raises
    before anything is sent."""

    tid2eid = True
    bias_vl = None


class AFDDeepseekV4DecoderLayer(native.DeepseekV4DecoderLayer):
    """DeepSeek-V4 decoder layer with an FFN-boundary synchronous split."""

    # Patch reason: native DeepSeek-V4 always constructs Attention and FFN.
    # Patch functionality: allocate only the stage owned by the active AFD role
    # and pin sequence parallelism off (the native derivation would enable SP
    # for AFD DP>1 layouts, which the synchronous AFD boundary does not
    # support). Attention uses AFD's subclass of the selected attention class,
    # which skips attention on padding-only DBO stages. vLLM's own decoder-layer
    # forward then runs unchanged.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.32.0, vllm/models/deepseek_v4/nvidia/model.py
    # Commit: 5df63a7203cdb9328d824a27b682e77c7b9928be
    def __init__(
        self,
        vllm_config,
        prefix,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
    ):
        # ### PATCH START: construct a role-local decoder stage.
        nn.Module.__init__(self)
        afd_config = parse_afd_config(vllm_config, validate=False)
        layer_idx = int(prefix.rsplit(".", maxsplit=1)[-1])
        # Native derives SP from the EP/TP/DP layout; AFD splits roles across
        # dedicated workers and requires full-token boundary payloads.
        self.use_sequence_parallel = False
        # ### PATCH END

        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        # ### PATCH START: guarded Attention; its MoE block gets remote experts.
        if afd_config.role == "attention":
            attn_cls = afd_v4_attention_cls(native._select_dsv4_attn_cls(vllm_config))
            self.attn = attn_cls(
                vllm_config,
                prefix=f"{prefix}.attn",
                topk_indices_buffer=topk_indices_buffer,
                aux_stream_list=aux_stream_list,
            )
            # vLLM's MoE block always builds local experts. For this one
            # constructor call its FusedMoEFactory name reaches build_expert()
            # (RFC #630, option B). This constructor owns the swap from reading
            # vLLM's factory until restoring it; other Attention constructors
            # wait. Over DeepEP M2N, Attention keeps the gate, its routing
            # tables and the shared experts, and sends the routes.
            routes_on_attention = _routes_on_attention(afd_config)
            with _FACTORY_SWAP_LOCK:
                native_factory = native.FusedMoEFactory
                if native_factory is not fused_moe.FusedMoEFactory:
                    raise RuntimeError(
                        "deepseek_v4.FusedMoEFactory is already replaced"
                    )

                def remote_experts(**kwargs: Any) -> nn.Module:
                    if routes_on_attention:
                        for name in _BUILD_EXPERT_ARGS:
                            kwargs.pop(name, None)
                        # As native: the router scales the top-k weights.
                        kwargs.setdefault("apply_routed_scale_to_output", False)
                        return build_expert(vllm_config, **kwargs)
                    for name in _FFN_OWNED_FACTORY_ARGS:
                        kwargs.pop(name, None)
                    return build_expert(vllm_config, gate=None, **kwargs)

                native.FusedMoEFactory = remote_experts
                try:
                    self.ffn = native.DeepseekV4MoE(
                        vllm_config,
                        prefix=f"{prefix}.ffn",
                        use_sequence_parallel=self.use_sequence_parallel,
                        num_hash_layers=config.mlp_layer_types.count("hash_moe"),
                    )
                finally:
                    native.FusedMoEFactory = native_factory
            if not routes_on_attention:
                # The FFN role runs the gate and the shared experts.
                self.ffn.gate = _FFNOwnedGate()
                self.ffn.shared_experts = None
        elif afd_config.role == "ffn":
            self.attn = native.PPMissingLayer()
            self.ffn = native.DeepseekV4MoE(
                vllm_config,
                prefix=f"{prefix}.ffn",
                use_sequence_parallel=self.use_sequence_parallel,
                # Upstream 0.34 derives this from the layer schedule; the
                # checkpoint's own num_hash_layers field is no longer read on
                # this path (nvidia/model.py:614).
                num_hash_layers=config.mlp_layer_types.count("hash_moe"),
            )
        else:
            raise ValueError(f"unsupported AFD role {afd_config.role!r}")
        # ### PATCH END

        # ### PATCH START: mHC state and normalization are Attention-owned.
        if afd_config.role == "ffn":
            return
        # ### PATCH END
        self.attn_norm = native.RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = native.RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_attn_fn_broadcast: torch.Tensor | None = None
        self.hc_ffn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32),
            requires_grad=False,
        )
        if vllm_config.kernel_config.enable_jit_warmup:
            # MHC pre/post kernels execute only on the Attention role; the FFN
            # role returns above without mHC state, so it skips the warmup.
            from vllm.model_executor.kernels.mhc.tilelang_kernels import (
                _HC_PRENORM_GEMM_TILELANG_KERNEL,
                _MHC_FUSED_TILELANG_KERNEL,
                _MHC_POST_TILELANG_KERNEL,
                _MHC_PRE_BIG_FUSE_TILELANG_KERNEL,
            )
            from vllm.utils.deep_gemm import is_deep_gemm_supported

            include_pre_gemm_splits = is_deep_gemm_supported()
            _MHC_PRE_BIG_FUSE_TILELANG_KERNEL.register_warmup(
                vllm_config,
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
                use_norm_weight=True,
                include_pre_gemm_splits=include_pre_gemm_splits,
                include_broadcast_splits=(
                    native.get_pp_group().is_first_rank and layer_idx == 0
                ),
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=self.hc_post_alpha,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                norm_eps=(
                    self.attn_norm.variance_epsilon,
                    self.ffn_norm.variance_epsilon,
                ),
                broadcast_norm_eps=self.attn_norm.variance_epsilon,
            )
            if not include_pre_gemm_splits:
                _HC_PRENORM_GEMM_TILELANG_KERNEL.register_warmup(
                    vllm_config,
                    hidden_size=self.hidden_size,
                    hc_mult=self.hc_mult,
                    n_out=self.hc_mult * (2 + self.hc_mult),
                )
            _MHC_POST_TILELANG_KERNEL.register_warmup(
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
            )
            _MHC_FUSED_TILELANG_KERNEL.register_warmup(
                vllm_config,
                hidden_size=self.hidden_size,
                hc_mult=self.hc_mult,
            )

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """Execute the complete native V4 MoE, including its native router."""
        if not isinstance(self.attn, native.PPMissingLayer):
            raise RuntimeError("DeepSeek-V4 FFN compute is FFN-role only")
        if input_ids is None:
            raise RuntimeError("DeepSeek-V4 FFN compute requires input_ids")
        return self.ffn(hidden_states, input_ids)


class AFDDeepseekV4Model(native.DeepseekV4Model):
    """Role-aware DeepSeek-V4 model retaining mHC exclusively on Attention."""

    # Patch reason: native DeepSeek-V4 allocates every decoder stage and stream.
    # Patch functionality: build role-aware layers and Attention-only resources
    # and pin sequence parallelism off (the native derivation would enable SP
    # for AFD DP>1 layouts, which the synchronous AFD boundary does not
    # support).
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.32.0, vllm/models/deepseek_v4/nvidia/model.py
    # Commit: 5df63a7203cdb9328d824a27b682e77c7b9928be
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # ### PATCH START: validate the deliberately narrow first release.
        nn.Module.__init__(self)
        self.afd_config = parse_afd_config(vllm_config, validate=False)
        if native.current_platform.device_type != "cuda":
            raise RuntimeError("AFD DeepSeek-V4 supports CUDA only")
        routes_on_attention = _routes_on_attention(self.afd_config)
        if (
            not routes_on_attention
            and self.afd_config.connector != "P2pNcclAFDConnector"
        ):
            raise RuntimeError(
                "AFD DeepSeek-V4 requires the synchronous P2pNcclAFDConnector "
                f"or {' or '.join(DEEPEP_M2N_CONNECTORS)}",
            )
        if self.afd_config.compute_gate_on_attention != routes_on_attention:
            raise RuntimeError(
                "AFD DeepSeek-V4 requires compute_gate_on_attention=true with "
                f"{' or '.join(DEEPEP_M2N_CONNECTORS)} and false otherwise",
            )
        # AFD pins V4's sequence parallelism off (below), so every Attention
        # TP rank would send all the tokens.
        if (
            routes_on_attention
            and vllm_config.parallel_config.tensor_parallel_size != 1
        ):
            raise RuntimeError(
                f"AFD DeepSeek-V4 with {self.afd_config.connector} requires "
                "tensor_parallel_size=1",
            )
        # Speculative decoding is allowed: Attention keeps the MTP hidden states.
        reject_unsupported_features(vllm_config, "DeepSeek-V4", "LoRA")
        # ### PATCH END

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.parallel_config = vllm_config.parallel_config
        self.use_native_mega_moe = (
            vllm_config.kernel_config.moe_backend in native.NATIVE_MEGA_MOE_BACKENDS
        )
        # ### PATCH START: MegaMoE has unproven role-local finalization semantics.
        if vllm_config.kernel_config.moe_backend in native.MEGA_MOE_BACKENDS:
            raise RuntimeError("AFD DeepSeek-V4 does not support MegaMoE")
        # Native derives SP from the EP/TP/DP layout; AFD splits roles across
        # dedicated workers and requires full-token boundary payloads.
        self.use_sequence_parallel = False
        # ### PATCH END
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        # ### PATCH START: CUDA streams and sparse-index buffers are Attention-owned.
        if self.afd_config.role == "attention":
            aux_stream_list = [torch.cuda.Stream() for _ in range(3)]
            self.topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.index_topk,
                dtype=torch.int32,
            )
        else:
            aux_stream_list = None
            self.topk_indices_buffer = None
        # ### PATCH END

        if native.get_pp_group().is_first_rank or native.spec_decode_needs_target_embed(
            vllm_config
        ):
            self.embed_tokens = native.VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = native.PPMissingLayer()

        # ### PATCH START: use the pinned role-aware layer constructor.
        self.start_layer, self.end_layer, self.layers = native.make_layers(
            config.num_hidden_layers,
            lambda prefix: AFDDeepseekV4DecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                aux_stream_list=aux_stream_list,
            ),
            prefix=f"{prefix}.layers",
        )
        # ### PATCH END
        self.has_local_hash_moe = self.start_layer < min(
            self.end_layer, config.mlp_layer_types.count("hash_moe")
        )

        if native.get_pp_group().is_last_rank:
            self.norm = native.RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = native.PPMissingLayer()

        # ### PATCH START: final mHC state is constructed only on Attention.
        if self.afd_config.role == "attention":
            self.hc_head_fn = nn.Parameter(
                torch.empty(self.hc_mult, self.hc_dim, dtype=torch.float32),
                requires_grad=False,
            )
            self.hc_head_base = nn.Parameter(
                torch.empty(self.hc_mult, dtype=torch.float32),
                requires_grad=False,
            )
            self.hc_head_scale = nn.Parameter(
                torch.empty(1, dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.hc_head_fn = None
            self.hc_head_base = None
            self.hc_head_scale = None
        spec_config = vllm_config.speculative_config
        needs_mtp_hidden_states = spec_config is not None and (
            spec_config.use_eagle() or spec_config.uses_draft_model()
        )
        if (
            self.afd_config.role == "attention"
            and native.get_pp_group().is_last_rank
            and needs_mtp_hidden_states
        ):
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_dim,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None
        if (
            self.afd_config.role == "attention"
            and vllm_config.kernel_config.enable_jit_warmup
            and native.get_pp_group().is_last_rank
        ):
            # The hc-head kernel runs only on the Attention role; the FFN role
            # never finalizes the mHC stream, so it skips the warmup.
            from vllm.model_executor.kernels.mhc.tilelang_kernels import (
                _HC_HEAD_FUSED_TILELANG_KERNEL,
            )

            _HC_HEAD_FUSED_TILELANG_KERNEL.register_warmup(
                hidden_size=config.hidden_size,
                hc_mult=self.hc_mult,
                rms_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
            )
        # ### PATCH END

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        *,
        input_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.layers[layer_idx].compute_ffn_output(
            hidden_states,
            input_ids=input_ids,
        )

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(range(int(self.config.num_hidden_layers)))

    def get_routed_experts(self, layer_idx: int) -> "RoutedExperts":
        """FFN only: the vLLM module holding one MoE layer's local experts."""
        return self.layers[layer_idx].ffn.experts.routed_experts

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        """Return native expert mappings only where real experts are owned."""
        if self.afd_config.role == "attention":
            return []
        return super().get_expert_mapping()

    def finalize_mega_moe_weights(self) -> None:
        """MegaMoE is rejected before allocation, so no finalizer is needed."""

    def finalize_mhc_broadcast_weights(self) -> None:
        """Finalize only the Attention-owned first-layer broadcast matrix."""
        if self.afd_config.role == "ffn":
            return
        super().finalize_mhc_broadcast_weights()


class AFDDeepseekV4ForCausalLM(native.DeepseekV4ForCausalLM):
    """DeepSeek-V4 causal LM exposing the GPU FFN-runner model contract."""

    model_cls = AFDDeepseekV4Model
    afd_requires_input_ids = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        self.afd_config = parse_afd_config(vllm_config, validate=False)
        self.afd_role = self.afd_config.role
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        *,
        input_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.model.compute_ffn_output(
            hidden_states,
            layer_idx,
            input_ids=input_ids,
        )

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return self.model.get_experts_layer_indices()

    def get_routed_experts(self, layer_idx: int) -> "RoutedExperts":
        return self.model.get_routed_experts(layer_idx)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            filter_role_weights(
                weights,
                role=self.afd_role,
                classify=partial(
                    _checkpoint_weight_roles,
                    routes_on_attention=_routes_on_attention(self.afd_config),
                ),
            ),
        )


__all__ = ["AFDDeepseekV4ForCausalLM"]
