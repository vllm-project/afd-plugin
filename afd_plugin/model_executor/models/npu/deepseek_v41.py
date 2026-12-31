# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""V4.1 AFD: native Attention/Engram/HC on A, routed experts on F.

The current vLLM quantization detector needs explicit
``--quantization deepseek_v4_fp8`` for this FP4/E8M0 checkpoint.
"""

from collections.abc import Iterable
from copy import copy

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers import fused_moe
from vllm.v1.worker.ubatching import dbo_current_ubatch_id
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.models.deepseek_v41 import model as native
from vllm_ascend.models.deepseek_v41.vl_model import (
    AscendDeepseekV41ForCausalLM,
)
from vllm_ascend.ops.fused_moe.router.fused_topk_router import (
    DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID,
    DEEPSEEK_V4_IMAGE_SENTINEL_COUNT,
    select_deepseek_v4_vision_experts,
)

from afd_plugin.compat.npu.forward_context import get_afd_parent_rows
from afd_plugin.compat.npu.runtime_config import (
    uses_v41_local_replay,
    v41_single_batch_config,
)
from afd_plugin.compat.patches.npu.v41_dbo import (
    uses_private_engram_dbo,
)
from afd_plugin.config import AFD_ASYNC_CONNECTOR, parse_afd_config
from afd_plugin.config_utils import cam_dynamic_quant, cam_version
from afd_plugin.model_executor.ffn.npu.expert_weights import (
    ExpertWeightBundle,
    expert_weight_bundle,
    release_routed_expert_weights,
)
from afd_plugin.model_executor.ffn.npu.remote import local_hash_input_ids
from afd_plugin.model_executor.ffn.remote import build_expert
from afd_plugin.model_executor.models._weight_utils import (
    ATTENTION_ROLE,
    BOTH_ROLES,
    FFN_ROLE,
    filter_role_weights,
    layer_weight_path,
)
from afd_plugin.model_executor.models.npu.v41_decode_graph import enable_decode_graphs
from afd_plugin.model_executor.models.npu.v41_microbatch import current_ubatch_index
from afd_plugin.model_executor.models.npu.v41_numeric_policy import (
    SHORT_PREFILL_TILE,
    V41NumericPolicy,
)
from afd_plugin.model_executor.models.npu.v41_shared_experts import (
    AFDDeepseekV41SharedExperts,
    resolve_v41_routed_quant_type,
)

_SELECT_TOPK_GROUP = 1
_SQRT_SOFTPLUS = 2


def _is_verified_stable_v41_routing_scope(vllm_config: VllmConfig) -> bool:
    """Gate fused V4.1 routing on the verified rollout compatibility scope.

    Keeps CAM type / PD topology / async_dp / enforce_eager checks out of
    ``V41NumericPolicy`` so the numeric policy stays orthogonal.
    """
    afd = parse_afd_config(vllm_config, validate=False)
    extra = afd.connector_extra_config or {}
    return bool(
        afd.async_dp
        and cam_version(extra, role="attention") == "v2"
        and cam_dynamic_quant(extra) == 0
        and extra.get("attention_topology", "mixed") == "mixed"
        and vllm_config.model_config.enforce_eager
    )
# On arch35, row-dependent K reductions in a short V4.1 Flash prefill
# can change a close top-k or EOS choice. Keep the native decode and
# large GEMM paths. The device tests cover the intermediate row sizes.


def _checkpoint_weight_roles(name: str) -> frozenset[str]:
    """F loads native expert owners; only A executes gate and shared experts."""
    path = layer_weight_path(name)
    if path is not None:
        _, stage, remainder = path
        if stage in ("ffn", "mlp") and remainder and remainder[0] == "experts":
            return FFN_ROLE
        if stage in ("ffn", "mlp") and remainder and remainder[0] == "gate":
            return BOTH_ROLES
    return ATTENTION_ROLE


class AFDDeepseekV41MoE(nn.Module):
    """Keep V4.1's gate/shared MLP and send native routes through existing CAM."""

    def __init__(
        self,
        *,
        config,
        vllm_config,
        prefix: str,
        layer_idx: int,
        is_draft_layer: bool = False,
    ):
        super().__init__()
        self.config = config
        self.gate = native.GateLinear(
            input_size=config.hidden_size,
            output_size=config.n_routed_experts,
            bias=False,
            out_dtype=torch.float32,
            force_fp32_compute=torch.get_default_dtype() != torch.bfloat16,
            prefix=f"{prefix}.gate",
            return_bias=False,
        )
        self.gate.bias_vl = (
            nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
            if not is_draft_layer and config.vision_n_layers > 0
            else None
        )
        uses_hash = not is_draft_layer and layer_idx < config.num_hash_layers
        self.numeric_policy = V41NumericPolicy.from_gate(
            vllm_config,
            gate_dtype=self.gate.weight.dtype,
            gate_shape=tuple(self.gate.weight.shape),
            has_vision_bias=self.gate.bias_vl is not None,
            norm_topk_prob=config.norm_topk_prob,
            hardware_supports_fused_router=(
                get_current_hardware_profile().supports(
                    HardwareCapability.MOE_GATING_TOP_K_HASH_VISION
                )
                and _is_verified_stable_v41_routing_scope(vllm_config)
            ),
        )
        self.gate.tid2eid = (
            nn.Parameter(
                torch.zeros(
                    config.vocab_size, config.num_experts_per_tok, dtype=torch.int32
                ),
                requires_grad=False,
            )
            if uses_hash
            else None
        )
        self.gate.e_score_correction_bias = (
            None
            if uses_hash
            else nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))
        )
        self.experts = build_expert(
            vllm_config,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            scoring_func=config.scoring_func,
            routed_scaling_factor=config.routed_scaling_factor,
            prefix=f"{prefix}.experts",
        )
        self.experts.layer_idx = layer_idx
        self.shared_experts: AFDDeepseekV41SharedExperts | None
        if config.n_shared_experts:
            routed_quant_type = resolve_v41_routed_quant_type(
                vllm_config.quant_config,
                self.experts.routed_experts,
                f"{prefix}.experts",
                lora_enabled=vllm_config.lora_config is not None,
            )
            self.shared_experts = AFDDeepseekV41SharedExperts(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size
                * config.n_shared_experts,
                hidden_act=config.hidden_act,
                swiglu_limit=config.swiglu_limit,
                quant_config=vllm_config.quant_config,
                reduce_results=True,
                is_sequence_parallel=vllm_config.parallel_config.use_sequence_parallel_moe,
                prefix=f"{prefix}.shared_experts",
                routed_quant_type=routed_quant_type,
            )
        else:
            self.shared_experts = None

    def _gate_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        rows = hidden_states.shape[0]
        if (
            hidden_states.device.type != "npu"
            or hidden_states.dtype != torch.bfloat16
            or not self.numeric_policy.may_tile_short_prefill(rows)
        ):
            return self.gate(hidden_states)
        parent_rows = get_afd_parent_rows(
            get_forward_context(),
            default_rows=rows,
        )
        if not self.numeric_policy.tiles_short_prefill(rows, parent_rows):
            return self.gate(hidden_states)

        # AscendGateLinear (7dcdb690) uses a bias-free BF16 GEMM with FP32
        # output. The right operand's stride also controls K reduction.
        # Materialize it once per short prefill, leaving the weight intact.
        weight = self.gate.weight.t().contiguous()
        extra = -rows % SHORT_PREFILL_TILE
        if extra:
            hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, extra))
        if rows <= SHORT_PREFILL_TILE:
            return torch.mm(hidden_states, weight, out_dtype=torch.float32)[:rows]
        logits = [
            torch.mm(part, weight, out_dtype=torch.float32)
            for part in hidden_states.split(SHORT_PREFILL_TILE)
        ]
        return torch.cat(logits)[:rows]

    def forward(self, hidden_states, input_ids=None, already_sequence_parallel=False):
        if not hidden_states.shape[0]:
            # An empty replay stage must still publish each layer's generation.
            shape = (0, self.config.num_experts_per_tok)
            return self.experts(
                hidden_states,
                router_logits=hidden_states,
                attention_routing=(
                    hidden_states.new_empty(shape, dtype=torch.float32),
                    hidden_states.new_empty(shape, dtype=torch.int32),
                ),
                shared_experts=self.shared_experts,
            )
        return self.run_experts(hidden_states, *self.route(hidden_states, input_ids))

    def route(self, hidden_states, input_ids):
        # 原生 Model 已将 token/IDs 一起分片；此处不再次切分或执行 native MoE 通信。
        if self.config.scoring_func != "sqrtsoftplus":
            raise ValueError("V4.1 CAM routing requires sqrtsoftplus")
        ids = local_hash_input_ids(
            input_ids=input_ids, router_tokens=hidden_states.shape[0]
        )
        logits = self._gate_logits(hidden_states)
        sentinel = getattr(
            self.config, "image_sentinel_base_id", DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID
        )
        if logits.device.type == "npu" and self.numeric_policy.fused_router:
            # Match AscendFusedTopKRouter at 7dcdb690. AFD already owns local
            # IDs, so skip the native router's DP gather. The fused op maps
            # padding (-1) to zero and incorporates the routed scale once.
            weights, expert_ids, _ = torch.ops._C_ascend.moe_gating_top_k_hash(
                x=logits,
                k=self.config.num_experts_per_tok,
                bias=self.gate.e_score_correction_bias,
                input_ids=ids,
                tid2eid=self.gate.tid2eid,
                routed_scaling_factor=self.config.routed_scaling_factor,
                group_select_mode=_SELECT_TOPK_GROUP,
                norm_type=_SQRT_SOFTPLUS,
                bias_vl=self.gate.bias_vl,
                image_sentinel_lo=sentinel,
                image_sentinel_count=DEEPSEEK_V4_IMAGE_SENTINEL_COUNT,
            )
            return logits, weights.to(torch.float32), expert_ids.to(torch.int64)

        ids = torch.where(ids == -1, 0, ids)
        bias_vl = self.gate.bias_vl
        if bias_vl is None:
            bias_vl = logits.new_zeros((self.config.n_routed_experts,))
        weights, expert_ids = select_deepseek_v4_vision_experts(
            router_logits=logits,
            input_ids=ids,
            tid2eid=self.gate.tid2eid,
            bias_vl=bias_vl,
            text_bias=self.gate.e_score_correction_bias,
            top_k=self.config.num_experts_per_tok,
            renormalize=self.config.norm_topk_prob,
            routed_scaling_factor=self.config.routed_scaling_factor,
            image_sentinel_lo=sentinel,
        )
        return logits, weights.to(torch.float32), expert_ids

    def run_experts(self, hidden_states, logits, weights, expert_ids):
        torch.ops.vllm.afd_balance_routing_ids_(
            expert_ids, self.config.n_routed_experts, False
        )
        return self.experts(
            hidden_states,
            router_logits=logits,
            attention_routing=(weights, expert_ids),
            shared_experts=self.shared_experts,
        )


class AFDDeepseekV41Attention(native.DeepseekV41Attention):
    """Resolve sparse index and A5 packed length buffers on the owning thread."""

    @property
    def shared_state(self):
        if self._stage_states is not None:
            return self._stage_states.current()
        return self._native_state

    @shared_state.setter
    def shared_state(self, state):
        self._native_state = state
        self._stage_states = None


class AFDDeepseekV41DecoderLayer(native.DeepseekV41DecoderLayer):
    """V4.1 block with the checkpoint's delayed mHC coefficient handoff."""

    attention_cls = native.DeepseekV41Attention
    _use_decode_graphs = False

    # Upstream: vllm_ascend/models/deepseek_v41/model.py.
    # Native has no MoE factory hook. Copy its constructor only, replacing the
    # routed MoE allocation. Keep the native write_kv and HC operators.
    # Signature matches upstream; draft construction is not registered here.
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config=None,
        topk_indices_buffer: torch.Tensor | None = None,
        is_draft_layer: bool = False,
    ) -> None:
        nn.Module.__init__(self)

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

        self.hidden_size = config.hidden_size
        max_position_embeddings = config.rope_parameters[
            "original_max_position_embeddings"
        ]
        # DecoderLayers are created with `make_layers` which passes the prefix
        # with the layer's index.
        layer_idx = int(prefix.split(sep=".")[-1])
        self.layer_idx = layer_idx
        self.norm_eps = config.rms_norm_eps
        self.use_sequence_parallel_moe = parallel_config.use_sequence_parallel_moe

        attn_cls = self.attention_cls
        if attn_cls is native.DeepseekV41Attention and uses_private_engram_dbo(
            vllm_config
        ):
            attn_cls = AFDDeepseekV41Attention

        self.self_attn = attn_cls(
            vllm_config=vllm_config,
            config=config,
            max_position_embeddings=max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            reduce_results=not self.use_sequence_parallel_moe,
        )

        # ### PATCH START: preserve mtp.i names but use F's global CAM domain.
        self.mlp = AFDDeepseekV41MoE(
            config=config,
            vllm_config=vllm_config,
            prefix=f"{prefix}.mlp",
            layer_idx=config.num_hidden_layers + layer_idx
            if is_draft_layer
            else layer_idx,
            is_draft_layer=is_draft_layer,
        )
        # ### PATCH END: global CAM layer IDs.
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
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        # Leave the TP partial sums for the reduce-scatter below. The mHC
        # and MoE paths then stay sharded between attention calls.
        if self.use_sequence_parallel:
            self.self_attn.wo_b.reduce_results = False
        has_engram = native._engram_enabled_for_runtime(config, vllm_config)
        self.engram: native.AscendEngram | None
        if (
            has_engram
            and not is_draft_layer
            and self.layer_idx in config.engram_layer_ids
        ):
            self.engram = native.AscendEngram(config, quant_config, f"{prefix}.engram")
        else:
            self.engram = None

    # Upstream: DeepseekV41DecoderLayer.hc_pre, Ascend 7dcdb690.
    # Arch35 chooses the K reduction from M. Keep short prefills on the
    # same tile when PA splits or coalesces requests. Each tile invokes
    # the native HC kernel until it offers batch-invariant reductions.
    # Signature matches upstream.
    def hc_pre(self, x, hc_fn, hc_scale, hc_base, pre_mix=None):
        # ### PATCH START: align short prefill HC reductions.
        rows = x.shape[0]
        if not self.mlp.numeric_policy.may_tile_short_prefill(rows):
            return super().hc_pre(x, hc_fn, hc_scale, hc_base, pre_mix)
        parent_rows = get_afd_parent_rows(
            get_forward_context(),
            default_rows=rows,
        )
        if self.mlp.numeric_policy.tiles_short_prefill(rows, parent_rows):
            chunks = []
            for start in range(0, x.shape[0], SHORT_PREFILL_TILE):
                stop = start + SHORT_PREFILL_TILE
                part = x[start:stop]
                mix = None if pre_mix is None else pre_mix[start:stop]
                rows = part.shape[0]
                extra = SHORT_PREFILL_TILE - rows
                if extra:
                    part = nn.functional.pad(part, (0, 0, 0, 0, 0, extra))
                    if mix is not None:
                        mix = nn.functional.pad(mix, (0, 0, 0, extra))
                outputs = super().hc_pre(part, hc_fn, hc_scale, hc_base, mix)
                chunks.append(tuple(t[:rows] for t in outputs))
            if len(chunks) == 1:
                return chunks[0]
            return tuple(torch.cat(ts) for ts in zip(*chunks, strict=True))
        # ### PATCH END
        return super().hc_pre(x, hc_fn, hc_scale, hc_base, pre_mix)

    # Upstream: vllm_ascend/models/deepseek_v41/model.py, 7dcdb690.
    # Only split admitted single-token children at the AFD routing boundary.
    # Delegate the full native path for all other shapes and execution modes.
    # Signature matches DeepseekV41DecoderLayer.forward.
    def forward(
        self,
        positions,
        hidden_states,
        pre_mix,
        llama_4_scaling=None,
        input_ids=None,
    ):
        # ### PATCH START: keep CAM and the residual join outside capture.
        if (
            self._use_decode_graphs
            and pre_mix is not None
            and input_ids is not None
            and llama_4_scaling is None
            and not self.use_sequence_parallel
        ):
            context = get_forward_context()
            stage = context.additional_kwargs.get("afd_v41_decode_stage")
            if stage is not None and current_ubatch_index() == stage.index:
                output = stage.prefix(self, context, hidden_states, pre_mix, input_ids)
                if output is not None:
                    residual, post, comb, mix, hidden, logits, weights, ids = output
                    x = self.mlp.run_experts(hidden, logits, weights, ids)
                    return self.hc_post(x, residual, post, comb), mix
        # ### PATCH END
        return super().forward(
            positions, hidden_states, pre_mix, llama_4_scaling, input_ids
        )

    # Upstream: DeepseekV41DecoderLayer.forward, single-token TP1 prefix.
    # The custom-op entry deliberately breaks capture. Call the pinned DSA
    # implementation directly, only with inline producers and no KV connector.
    def decode_prefix(self, hidden, mix, ids):
        # ### PATCH START: return the live routing outputs and residuals.
        x, post, comb, attn_pre = self.hc_pre(
            hidden, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, mix
        )
        q = self.input_layernorm(x)
        y = self.self_attn.v41_impl.forward(
            self.self_attn, None, q, torch.empty_like(q)
        )
        residual = self.hc_post(y, hidden, post, comb)
        x, post, comb, ffn_pre = self.hc_pre(
            residual, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, attn_pre
        )
        x = self.post_attention_layernorm(x)
        return residual, post, comb, ffn_pre, x, *self.mlp.route(x, ids)
        # ### PATCH END


class AFDDeepseekV41Model(native.DeepseekV41Model):
    # A 侧完全沿用 V4.1 Model.forward：Engram、共享 Attention 状态和延迟 HC。
    decoder_layer_cls = AFDDeepseekV41DecoderLayer

    def __init__(self, *, vllm_config, prefix=""):
        from afd_plugin.compat.patches.npu.engram_uva import use_chunked_registration
        from afd_plugin.compat.patches.npu.engram_shared import (
            AFDCrossServiceSharedUvaBuffer,
            install_cross_service_engram_loaders,
        )

        try:
            with use_chunked_registration(vllm_config):
                super().__init__(vllm_config=vllm_config, prefix=prefix)
                install_cross_service_engram_loaders(self)
        except BaseException as initialization_error:
            # A peer waiting on the primary codes table must observe setup
            # failures from any Engram buffer, including failures before the
            # checkpoint loader is installed.
            try:
                for module in self.modules():
                    buffer = getattr(module, "_codes_uva", None)
                    if (
                        isinstance(buffer, AFDCrossServiceSharedUvaBuffer)
                        and buffer.shared_owner
                    ):
                        buffer.mark_shared_error(
                            f"{type(initialization_error).__name__}: "
                            f"{initialization_error}"
                        )
            except Exception as status_error:
                logger.warning(
                    "Failed to publish Engram model initialization error: %s",
                    status_error,
                )
            raise
        self.uses_local_replay = uses_v41_local_replay(vllm_config)
        if (
            self.uses_local_replay
            and vllm_config.parallel_config.prefill_context_parallel_size > 1
        ):
            from afd_plugin.compat.patches.npu.v41_pa_compressor import (
                install_pa_compressor,
            )

            install_pa_compressor()
        if (
            self.uses_local_replay
            and (
                vllm_config.parallel_config.enable_dbo
                or vllm_config.parallel_config.use_ubatching
            )
            and vllm_config.cache_config.swa_bounded_replay
        ):
            # Native replay rejects a parent with ubatching. Each child runs
            # a native single batch with its own rows and forward context.
            self.decoder_replay_layers = native.make_decoder_replay(
                self, v41_single_batch_config(vllm_config)
            )
            if self.decoder_replay_layers is not None:
                name = f"{prefix}.decoder_replay" if prefix else "decoder_replay"
                self.decoder_replay_layer_name = name
                vllm_config.compilation_config.static_forward_context[name] = (
                    self.decoder_replay_layers
                )
        self.uses_engram_dbo = uses_private_engram_dbo(vllm_config)
        use_graphs = enable_decode_graphs(vllm_config)
        for layer in self.layers:
            if isinstance(layer, AFDDeepseekV41DecoderLayer):
                layer._use_decode_graphs = use_graphs
        if self.uses_engram_dbo:
            from afd_plugin.model_executor.models.npu.v41_microbatch import (
                V41AttentionStates,
            )

            # Parent lookup and both child reads share the ordered compute stream.
            self._engram_overlap_enabled = False
            states = V41AttentionStates(self.shared_attention_state)
            self.shared_attention_state: V41AttentionStates = states
            for layer in self.layers:
                if isinstance(layer, AFDDeepseekV41DecoderLayer):
                    layer.self_attn._stage_states = states


class AFDDeepseekV41LLMForCausalLM(native.AscendDeepseekV41LLMForCausalLM):
    model_cls = AFDDeepseekV41Model

    def get_model_state_cls(self):
        if self.afd_role == "attention" and self.model.uses_local_replay:
            from afd_plugin.model_executor.models.npu.v41_state import (
                AFDDeepseekV41ModelState,
            )

            return AFDDeepseekV41ModelState
        if self.afd_role == "attention" and self.model.uses_engram_dbo:
            from afd_plugin.model_executor.models.npu.v41_microbatch import (
                AFDEngramModelState,
            )

            return AFDEngramModelState
        return super().get_model_state_cls()

    # Native model/Engram construction is too large to duplicate. A delegates
    # unchanged; F constructs only MoE owners consumed by the native loader.
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        afd = parse_afd_config(vllm_config, validate=False)
        self.afd_role = afd.role
        if afd.role == "attention":
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            return
        nn.Module.__init__(self)
        self.config = native.normalize_deepseek_v41_config(
            vllm_config.model_config.hf_config
        )
        self.quant_config = vllm_config.quant_config
        self.filter_unused_checkpoint_weights = False
        self.model = nn.Module()
        self.model.has_engram = False
        self.model.layers = nn.ModuleList()
        moe_config = copy(self.config)
        object.__setattr__(moe_config, "n_shared_experts", None)
        for layer_idx in range(self.config.num_hidden_layers):
            layer = nn.Module()
            layer.layer_idx = layer_idx
            layer.mlp = native.DeepseekV41MoE(
                config=moe_config,
                parallel_config=vllm_config.parallel_config,
                quant_config=self.quant_config,
                prefix=f"{prefix}.model.layers.{layer_idx}.mlp",
            )
            self.model.layers.append(layer)
        self.num_moe_layers = len(self.model.layers)
        self.set_moe_parameters()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            filter_role_weights(
                weights,
                role=self.afd_role,
                classify=_checkpoint_weight_roles,
            )
        )


class AFDDeepseekV41ForCausalLM(AscendDeepseekV41ForCausalLM):
    """Independent V4.1 registration; no V4 model or forward substitution."""

    language_model_cls = AFDDeepseekV41LLMForCausalLM
    afd_requires_input_ids = False
    afd_requires_attention_routing = False

    # A retains the native multimodal wrapper. F must not allocate vision,
    # embeddings or Engram; its only consumer is the connector-driven backend.
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        afd = parse_afd_config(vllm_config, validate=False)
        if afd.connector != AFD_ASYNC_CONNECTOR or not afd.compute_gate_on_attention:
            raise ValueError(
                "V4.1 AFD requires CAMAsyncAFDConnector "
                "with compute_gate_on_attention=true"
            )
        if getattr(native.get_ascend_config(), "mix_placement", False):
            raise ValueError(
                "V4.1 AFD keeps shared experts on Attention; "
                "mix_placement is incompatible"
            )
        native.FusedMoEFactory = fused_moe.FusedMoEFactory
        self.afd_role = afd.role
        if afd.role == "attention":
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        else:
            nn.Module.__init__(self)
            self.config = native.normalize_deepseek_v41_config(
                vllm_config.model_config.hf_config
            )
            self.vision = None
            self.language_model = self.language_model_cls(
                vllm_config=vllm_config,
                prefix=native.maybe_prefix(prefix, "language_model"),
            )

    def get_mxfp_expert_layers(self) -> dict[int, native.DeepseekV41MoE]:
        return {
            layer.layer_idx: layer.mlp
            for layer in self.language_model.model.layers
            if isinstance(layer.mlp, native.DeepseekV41MoE)
        }

    def get_ffn_layer_id_limit(self) -> int:
        """Return the global model layer domain, independent of registered slots."""
        return int(self.config.num_hidden_layers)

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(self.get_mxfp_expert_layers())

    def get_expert_weight_bundles(self) -> dict[int, ExpertWeightBundle]:
        return {
            layer: expert_weight_bundle(
                layer, moe, routed_scaling_factor=moe.routed_scaling_factor
            )
            for layer, moe in self.get_mxfp_expert_layers().items()
        }

    def release_expert_weight_layers(self, layers: tuple[int, ...]) -> None:
        """Withdraw routed tensors after a backend owns an independent copy."""
        release_routed_expert_weights(
            layers,
            {
                layer: moe.experts.routed_experts
                for layer, moe in self.get_mxfp_expert_layers().items()
            },
        )
