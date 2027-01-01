# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek V4.1 AFD model wrapper for the Ascend native implementation.

The Ascend DSV4.1 implementation is not a DeepSeek V2 layer with different
dimensions.  Its decoder layer owns the source-shared DSA attention path, the
hyper-connection (HC) state transitions around attention and FFN, and optional
Engram n-gram lookup tables.  This adapter therefore keeps the native layer
forward path on the Attention role and replaces only the FFN module with the
AFD remote proxy.  The FFN role constructs the native ``DeepseekV41MoE`` block
and exposes it through the runner-facing ``compute_ffn_output`` hook. Async Mega
computes the gate and shared experts on Attention and exposes the rank-local
routed expert weights on FFN.

Engram tables, candidate buffers, and decoder replay belong to the Attention
role: only that role executes the backbone forward.  The FFN role declares
``has_engram = False`` and drops every ``engram`` checkpoint path.

"""

from collections.abc import Iterable
from copy import copy
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from vllm.config import ModelConfig, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers import fused_moe

from afd_plugin.compat.npu.runtime_config import v41_single_batch_config
from afd_plugin.config import CAMP2P_CONNECTOR, MEGA_CONNECTOR, parse_afd_config
from afd_plugin.model_executor.models._weight_utils import (
    filter_role_weights,
    layer_weight_path,
)
from afd_plugin.model_executor.models.model_utils import (
    AFDCausalLMHooks,
    AFDModelHooks,
)
from afd_plugin.model_executor.models.npu.deepseek_v4 import AFDDeepseekV4MoE

try:
    from vllm_ascend.models.deepseek_v41 import model as native

    from afd_plugin.model_executor.models.npu.deepseek_v41.mega_moe import (
        AFDDeepseekV41AttentionGateRemoteMoE,
    )
except ImportError as exc:  # pragma: no cover - only reachable off Ascend.
    raise ImportError(
        "DSV4.1 AFD support requires the vLLM-Ascend native DSV4.1 model"
    ) from exc

if TYPE_CHECKING:
    from afd_plugin.connectors.npu.async_mega.mega_layers import LayerWeights


_ATTENTION_ROLE = "attention"
_FFN_ROLE = "ffn"
_ATTENTION_ROLES = frozenset((_ATTENTION_ROLE,))
_FFN_ROLES = frozenset((_FFN_ROLE,))
_BOTH_ROLES = frozenset((_ATTENTION_ROLE, _FFN_ROLE))
_NO_ROLES: frozenset[str] = frozenset()
# Vision and draft tensors are never executed by the text-only AFD split.
_MULTIMODAL_NAME_PREFIXES = ("vision.", "aligner.", "image_")
_DEFERRED_NAME_PREFIXES = ("mtp.",)


def _refresh_ascend_fused_moe() -> None:
    """Bind native DSV4.1 MoE construction to the Ascend implementation."""
    # vLLM-Ascend applies this replacement during platform initialization,
    # while the DSV4.1 module keeps a module-level FusedMoEFactory binding.
    # Refresh it before either AFD role constructs its local model.
    if native.current_platform.device_type == "npu":
        native.FusedMoEFactory = fused_moe.FusedMoEFactory


def _checkpoint_weight_roles(
    name: str,
    *,
    attention_owns_engram: bool = False,
    mega: bool = False,
) -> frozenset[str]:
    """Return the AFD owner for a DeepSeek-V4.1 checkpoint path.

    DSV4.1 checkpoints use ``attn``/``ffn`` names while the Ascend runtime
    model exposes ``self_attn``/``mlp``.  The native loader performs that name
    conversion later, so filtering must understand both spellings here.

    CAMP2P keeps the complete MoE on FFN. Mega puts the active gate and
    shared experts on Attention, while the native FFN loader retains its gate.

    ``attention_owns_engram`` is False on the FFN role, which never allocates
    the n-gram tables; the FFN role must not receive their checkpoint paths.
    """

    name = name.removeprefix("model.")
    if name.startswith(_MULTIMODAL_NAME_PREFIXES) or name.startswith(
        _DEFERRED_NAME_PREFIXES
    ):
        return _NO_ROLES

    layer_path = layer_weight_path(name)
    if layer_path is None:
        return _BOTH_ROLES

    _, stage, tail = layer_path
    if stage in ("attn", "self_attn"):
        return _ATTENTION_ROLES
    if stage == "engram":
        return _ATTENTION_ROLES if attention_owns_engram else _NO_ROLES
    if stage in ("ffn", "mlp"):
        if mega and tail:
            if tail[0] == "shared_experts" or tail == ("gate", "bias_vl"):
                return _ATTENTION_ROLES
            if tail[0] == "gate":
                return _BOTH_ROLES
        return _FFN_ROLES
    if stage in (
        "attn_norm",
        "ffn_norm",
        "input_layernorm",
        "post_attention_layernorm",
    ) or stage.startswith("hc_"):
        return _ATTENTION_ROLES if mega else _BOTH_ROLES
    raise RuntimeError(f"unclassified DeepSeek-V4.1 checkpoint weight: {name}")


def _validate_supported_config(
    vllm_config: VllmConfig,
    afd_config: Any,
    config: Any,
) -> None:
    """Reject DeepSeek-V4.1 modes outside the initial Ascend AFD contract."""
    if native.current_platform.device_type != "npu":
        raise RuntimeError("AFD DeepSeek-V4.1 currently supports Ascend NPU only")
    mega = afd_config.connector == MEGA_CONNECTOR
    if not mega and afd_config.connector != CAMP2P_CONNECTOR:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 currently supports synchronous CAMP2pAFDConnector "
            "with FFN-side routing or CAMAsyncMegaAFDConnector with "
            "Attention-side routing",
        )
    model_config = cast(ModelConfig, vllm_config.model_config)
    multimodal_config = model_config.multimodal_config
    if (
        multimodal_config is not None
        and multimodal_config.language_model_only is not True
        and not (
            mega
            and multimodal_config.get_limit_per_prompt("image") == 0
            and not multimodal_config.enable_mm_embeds
        )
    ):
        raise RuntimeError(
            "AFD DeepSeek-V4.1 currently supports text-only execution only; "
            "pass --language-model-only",
        )
    if mega and not afd_config.compute_gate_on_attention:
        raise ValueError("DSV4.1 Mega requires Attention-side routing")
    if not mega and afd_config.compute_gate_on_attention:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 currently supports synchronous CAMP2pAFDConnector "
            "with FFN-side routing",
        )

    parallel_config = vllm_config.parallel_config
    if mega:
        if (
            parallel_config.tensor_parallel_size != 1
            or parallel_config.pipeline_parallel_size != 1
            or parallel_config.decode_context_parallel_size != 1
            or parallel_config.use_sequence_parallel_moe
            or (
                afd_config.role == _FFN_ROLE
                and (
                    parallel_config.prefill_context_parallel_size != 1
                    or parallel_config.use_ubatching
                    or parallel_config.enable_dbo
                )
            )
        ):
            raise ValueError(
                "DSV4.1 Mega requires TP1, PP1 and DCP1; FFN requires PCP1 and no DBO"
            )
        if not model_config.enforce_eager:
            raise ValueError("DSV4.1 Mega requires eager execution on both roles")
        if (
            afd_config.role == _ATTENTION_ROLE
            and native._engram_enabled_for_runtime(config, vllm_config)
            and native.get_engram_dp_size() > 1
            and not vllm_config.engram_config.dp_shared_memory
        ):
            raise ValueError(
                "Async DSV4.1 Attention requires Engram dp_shared_memory or EDP1"
            )
    if parallel_config.use_sequence_parallel_moe:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 does not support sequence-parallel MoE with "
            "the gate on FFN",
        )
    if parallel_config.enable_eplb:
        raise RuntimeError("AFD DeepSeek-V4.1 does not support EPLB")
    if parallel_config.pipeline_parallel_size != 1:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 does not support pipeline parallelism",
        )
    if not mega and parallel_config.prefill_context_parallel_size != 1:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 does not support prefill context parallelism",
        )
    if parallel_config.decode_context_parallel_size != 1:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 does not support decode context parallelism",
        )
    if vllm_config.speculative_config is not None:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 does not support speculative decoding",
        )
    if vllm_config.lora_config is not None:
        raise RuntimeError("AFD DeepSeek-V4.1 does not support LoRA")
    if not mega and bool(
        getattr(vllm_config.cache_config, "swa_bounded_replay", False)
    ):
        raise RuntimeError(
            "AFD DeepSeek-V4.1 does not support SWA bounded replay",
        )
    if (
        not mega
        and vllm_config.engram_config is not None
        and (bool(parallel_config.enable_dbo) or bool(parallel_config.use_ubatching))
    ):
        # vLLM states this constraint during engine config creation. AFD binds
        # its DBO connector settings in the worker, after that check, so restate
        # the constraint where the model is actually built.
        raise RuntimeError(
            "DeepSeek-V4.1 Engram does not support DBO or microbatching; "
            "disable --enable-dbo and set --ubatch-size to 0",
        )
    if getattr(config, "num_experts_per_tok", None) is None:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 requires a sparse MoE checkpoint",
        )


class AFDDeepseekV41MoE(AFDDeepseekV4MoE):
    """DSV4.1 AFD MoE shell.

    Reuses the V4 gate/shared/remote-experts container and only widens
    ``forward`` with the V4.1 decoder's ``already_sequence_parallel`` argument.
    The CAM payload carries exactly the shard the decoder produced, so the flag
    needs no further action here.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        hidden_states_fp32: torch.Tensor | None = None,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        del already_sequence_parallel
        return super().forward(
            hidden_states,
            input_ids=input_ids,
            hidden_states_fp32=hidden_states_fp32,
        )


class AFDDeepseekV41DecoderLayer(native.DeepseekV41DecoderLayer):
    """Role-local DSV4.1 decoder layer.

    The inherited native ``forward`` is intentionally retained.  On the
    Attention role it executes the full native HC/DSA/Engram sequence and the
    ``RemoteFFNProxy`` makes the AFD transfer at exactly the native FFN
    boundary.  The FFN role is connector-driven and does not call this full
    forward method; synchronous CAMP2P invokes ``compute_ffn_output`` instead.
    """

    # Upstream source: vllm-ascend 86f638ed289d480cac305f2a94b1fdbfbe74f3b5,
    # vllm_ascend/models/deepseek_v41/model.py::DeepseekV41DecoderLayer.__init__.
    # Patch reason: allocate Attention, FFN, and Engram weights only on their
    # AFD role.
    # Patch functionality: keep the target HC/SP layer contract and native
    # forward, replacing the Attention role's MoE with a remote module and the
    # FFN role's attention with no projection or FlashMLA load target.
    # Signature: matches upstream; no added parameters.
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config=None,
        topk_indices_buffer: torch.Tensor | None = None,
        is_draft_layer: bool = False,
    ) -> None:
        # ### PATCH START: initialize role-local decoder
        afd_config = parse_afd_config(vllm_config, validate=False)
        nn.Module.__init__(self)
        # ### PATCH END: initialize role-local decoder

        if config is None:
            config = native.normalize_deepseek_v41_config(
                vllm_config.model_config.hf_config
            )
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config
        self.prefill_context_parallel_size = (
            parallel_config.prefill_context_parallel_size
        )

        self.use_pcp = native.is_pcp_enabled(vllm_config)
        self.hidden_size = config.hidden_size
        max_position_embeddings = config.rope_parameters[
            "original_max_position_embeddings"
        ]
        # DecoderLayers are created with `make_layers` which passes the prefix
        # with the layer's index.
        layer_idx = int(prefix.split(sep=".")[-1])
        # ### PATCH START: AFD decoder metadata
        self.vllm_config = vllm_config
        self.config = config
        self.afd_role = afd_config.role
        self.is_moe_layer = True
        # ### PATCH END: AFD decoder metadata
        self.engram: native.AscendEngram | None
        self.layer_idx = layer_idx
        self.norm_eps = config.rms_norm_eps
        self.use_sequence_parallel = parallel_config.use_sequence_parallel_moe

        # ### PATCH START: role-local Attention and remote experts
        self.mlp: (
            AFDDeepseekV41MoE
            | AFDDeepseekV41AttentionGateRemoteMoE
            | native.DeepseekV41MoE
        )
        if afd_config.role == _ATTENTION_ROLE:
            self.self_attn = self.attention_cls(
                vllm_config=vllm_config,
                config=config,
                max_position_embeddings=max_position_embeddings,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                topk_indices_buffer=topk_indices_buffer,
                reduce_results=not self.use_sequence_parallel,
            )
            if afd_config.connector == MEGA_CONNECTOR:
                self.mlp = AFDDeepseekV41AttentionGateRemoteMoE(
                    config=config,
                    layer_idx=self.layer_idx,
                    prefix=f"{prefix}.mlp",
                    vllm_config=vllm_config,
                )
            else:
                self.mlp = AFDDeepseekV41MoE(
                    config=config,
                    layer_idx=self.layer_idx,
                    prefix=f"{prefix}.mlp",
                    vllm_config=vllm_config,
                    compute_gate_on_attention=False,
                    is_draft_layer=is_draft_layer,
                )
        elif afd_config.role == _FFN_ROLE:
            # Native FlashMLA packing skips layers without self_attn. A
            # PPMissingLayer placeholder still triggers the projection loader.
            _refresh_ascend_fused_moe()
            moe_config = config
            if afd_config.connector == MEGA_CONNECTOR:
                moe_config = copy(config)
                # The native FFN omits shared experts only for None.
                object.__setattr__(moe_config, "n_shared_experts", None)
                object.__setattr__(moe_config, "vision_n_layers", 0)
            self.mlp = native.DeepseekV41MoE(
                config=moe_config,
                parallel_config=parallel_config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                is_draft_layer=is_draft_layer,
            )
            if afd_config.connector == MEGA_CONNECTOR:
                self.engram = None
                return
        else:  # pragma: no cover - parse_afd_config validates role values.
            raise ValueError(f"Unsupported AFD role: {afd_config.role!r}")
        # Remote routing never consumes masked local MC2 rows. The native
        # decoder can fuse mHC, but has no local expert buffer to write into.
        self.use_deepgemm_mega_mhc = (
            afd_config.role == _ATTENTION_ROLE
            and config.hc_mult == 4
            and config.hidden_size % 1024 == 0
            and config.hc_sinkhorn_iters >= 1
            and native.supports_deepgemm_mega_mhc()
        )
        # ### PATCH END: role-local Attention and remote experts

        self.input_layernorm = native.RMSNorm(config.hidden_size, eps=self.norm_eps)
        self.post_attention_layernorm = native.RMSNorm(
            config.hidden_size, eps=self.norm_eps
        )
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.hc_mult = hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        # Leave the TP partial sums for the reduce-scatter below. The mHC
        # and MoE paths then stay sharded between attention calls.
        # ### PATCH START: FFN role has no attention projection
        if self.use_sequence_parallel and afd_config.role == _ATTENTION_ROLE:
            self.self_attn.wo_b.reduce_results = False
        self.fuse_o_proj_mm_reduce_scatter = (
            afd_config.role == _ATTENTION_ROLE and self._enable_wo_b_mm_reduce_scatter()
        )
        # ### PATCH END: FFN role has no attention projection
        # ### PATCH START: Attention-only Engram tables
        has_engram = (
            afd_config.role == _ATTENTION_ROLE
            and native._engram_enabled_for_runtime(config, vllm_config)
        )
        if (
            has_engram
            and not is_draft_layer
            and self.layer_idx in config.engram_layer_ids
        ):
            self.engram = native.AscendEngram(config, quant_config, f"{prefix}.engram")
        else:
            self.engram = None
        # ### PATCH END: Attention-only Engram tables

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        **_: Any,
    ) -> torch.Tensor:
        if not isinstance(self.mlp, native.DeepseekV41MoE):
            raise RuntimeError(
                "DSV4.1 compute_ffn_output requires the FFN role to own the MoE"
            )
        # Hash MoE layers take explicit token IDs from the CAM transfer.
        return self.mlp(hidden_states, input_ids=get_forward_context().input_ids)


class AFDDeepseekV41Model(AFDModelHooks, native.DeepseekV41Model):
    """DSV4.1 model with role-local Attention/FFN/Engram allocations."""

    fall_back_to_pt_during_load = False
    decoder_layer_cls = AFDDeepseekV41DecoderLayer

    # Upstream source: vllm-ascend 86f638ed289d480cac305f2a94b1fdbfbe74f3b5,
    # vllm_ascend/models/deepseek_v41/model.py::DeepseekV41Model.__init__.
    # Native initialization owns the full Engram lifetime and projection pools.
    # Its decoder_layer_cls hook lets both Attention roles keep that large path
    # intact. FFN must skip all attention storage, including on failed loads.
    # Signature: matches upstream; no added parameters.
    def __init__(self, *, vllm_config, prefix=""):
        # ### PATCH START: delegate Attention and isolate FFN storage
        afd_config = parse_afd_config(vllm_config, validate=False)
        config = native.normalize_deepseek_v41_config(
            vllm_config.model_config.hf_config
        )
        _validate_supported_config(vllm_config, afd_config, config)
        self.vllm_config = vllm_config
        self.afd_config = afd_config
        if afd_config.role == _ATTENTION_ROLE:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            return

        nn.Module.__init__(self)
        self.config = config
        self.has_engram = False
        self.engram_hash = None
        self.engram_offload_pool = None
        self.decoder_replay_layers = None
        self.topk_indices_buffer = None
        self.hc_mult = config.hc_mult
        # PP is rejected above. Keep the shared checkpoint scaffolding the
        # native loader expects on the only stage, without a DSA workspace.
        self.embed_tokens = native.VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        self.start_layer, self.end_layer, self.layers = native.make_layers(
            config.num_hidden_layers,
            lambda prefix: self.decoder_layer_cls(vllm_config, prefix, config=config),
            prefix=f"{prefix}.layers",
        )
        self.norm = native.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = self._make_empty_intermediate_tensors
        # ### PATCH END: delegate Attention and isolate FFN storage

    # The native ALLGATHER cache assumes a local router. Both AFD Attention
    # shells transfer or consume token IDs in the current connector handoff.
    # Ascend 86f638ed invokes this hook just after skipping DBO replay and
    # before committing Engram resources. Build single-batch replay here so
    # native cleanup covers failures until Ascend supports DBO replay.
    def _init_routing_input_ids_cache(self, vllm_config: VllmConfig) -> None:
        # ### PATCH START: install Mega replay inside native initialization
        if (
            vllm_config.parallel_config.use_ubatching
            and vllm_config.cache_config.swa_bounded_replay
        ):
            self.decoder_replay_layers = native.make_decoder_replay(
                self, v41_single_batch_config(vllm_config)
            )
        # ### PATCH END: install Mega replay inside native initialization

    # Ascend 86f638ed now dispatches replay and resets FlashMLA state directly
    # on the model. Select the active stage without mutating the shared model
    # across DBO yields. Remove when native replay supports microbatches.
    def _active_stage(self):
        if (
            self.vllm_config.parallel_config.use_ubatching
            and native.is_forward_context_available()
        ):
            return get_forward_context().additional_kwargs.get("afd_v41_stage")
        return None

    @property
    def decoder_replay_layers(self):
        stage = self._active_stage()
        if stage is not None and stage.decoder_replay_state is not None:
            return stage.decoder_replay_state.layers
        return self._decoder_replay_layers

    @decoder_replay_layers.setter
    def decoder_replay_layers(self, layers):
        self._decoder_replay_layers = layers

    @property
    def shared_attention_state(self):
        stage = self._active_stage()
        return (
            self._shared_attention_state
            if stage is None
            else stage.shared_attention_state
        )

    @shared_attention_state.setter
    def shared_attention_state(self, shared):
        self._shared_attention_state = shared

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer.layer_idx
            for layer in self.layers
            if isinstance(layer, AFDDeepseekV41DecoderLayer)
            and isinstance(layer.mlp, native.DeepseekV41MoE)
        )


class AFDDeepseekV41ForCausalLM(
    AFDCausalLMHooks,
    native.AscendDeepseekV41LLMForCausalLM,
):
    """Ascend DSV4.1 causal LM wrapper for AFD.

    The native text class builds the backbone, LM head, and MoE metadata
    through ``model_cls``, so this wrapper only overrides the model class and
    adds the role-aware weight filter and runner-facing hooks.
    """

    model_cls = AFDDeepseekV41Model
    model: AFDDeepseekV41Model

    # Synchronous FFN consumes token IDs for Hash routing. Mega routes on Attention.
    afd_requires_input_ids = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        self.afd_config = parse_afd_config(vllm_config, validate=False)
        self.afd_role = self.afd_config.role
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Only the gate-on-Attention configuration gives Attention a router; with
        # the gate on FFN its MoE slot is a parameter-free transfer shell.
        role_weights = filter_role_weights(
            weights,
            role=self.afd_role,
            classify=partial(
                _checkpoint_weight_roles,
                attention_owns_engram=bool(self.model.has_engram),
                mega=self.afd_config.connector == MEGA_CONNECTOR,
            ),
        )
        loaded = super().load_weights(role_weights)
        return loaded

    def get_model_state_cls(self):
        if (
            self.afd_config.connector != MEGA_CONNECTOR
            or self.afd_role != _ATTENTION_ROLE
        ):
            return super().get_model_state_cls()
        from afd_plugin.model_executor.models.npu.deepseek_v41.state import (
            AFDDeepseekV41ModelState,
        )

        return AFDDeepseekV41ModelState

    def get_mega_expert_weights(self, rank: int) -> dict[int, "LayerWeights"]:
        from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (
            extract_mega_expert_weights,
        )

        if self.afd_role == _ATTENTION_ROLE:
            from afd_plugin.connectors.npu.async_mega.mega_weights import (
                convert_shared_weights,
            )

            bank = {}
            for layer in self.model.layers:
                shared = layer.mlp.shared_experts
                if shared is None:
                    raise ValueError(
                        "AsyncMega requires one shared expert on Attention"
                    )
                bank[layer.layer_idx] = convert_shared_weights(shared)
                # Recv owns the packed projection from here on.
                layer.mlp.shared_experts = None
            return bank
        return extract_mega_expert_weights(
            self.model.layers,
            rank,
            self.config.hidden_size,
            self.config.moe_intermediate_size,
        )


__all__ = [
    "AFDDeepseekV41DecoderLayer",
    "AFDDeepseekV41ForCausalLM",
    "AFDDeepseekV41Model",
]
