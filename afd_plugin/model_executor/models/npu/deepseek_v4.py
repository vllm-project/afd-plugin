# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek V4 AFD model wrapper for the Ascend native implementation.

The Ascend DSV4 implementation is not a DeepSeek V2 layer with different
dimensions.  Its decoder layer owns the DSA attention path and the
hyper-connection (HC) state transitions around both attention and FFN.  This
adapter therefore keeps the native layer forward path on the Attention role
and replaces only the MoE with an AFD runner.  The FFN role
constructs the native MoE module and exposes it through the runner-facing
``compute_ffn_output`` hook.
"""

from collections.abc import Iterable
from copy import copy
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from transformers import DeepseekV2Config
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.sequence import IntermediateTensors

from afd_plugin.compat.npu.afd_async_mxfp_stack import (
    load_afd_async_attention_extension,
)
from afd_plugin.compat.npu.ops import uses_afd_async_registered_buffers
from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    CAMP2P_CONNECTOR,
    MEGA_CONNECTOR,
    parse_afd_config,
)
from afd_plugin.connectors import AFDExpertRoutingSpec
from afd_plugin.distributed.topology import resolve_role_rank
from afd_plugin.model_executor.ffn.npu.remote import local_hash_input_ids
from afd_plugin.model_executor.ffn.remote import build_expert
from afd_plugin.model_executor.models._weight_utils import (
    ATTENTION_ROLE,
    BOTH_ROLES,
    FFN_ROLE,
    filter_role_weights,
    layer_weight_path,
)

try:
    from vllm_ascend.models.deepseek_v4 import model as native
except ImportError as exc:  # pragma: no cover - only reachable off Ascend.
    raise ImportError(
        "DSV4 AFD support requires the vLLM-Ascend native DSV4 model"
    ) from exc

if TYPE_CHECKING:
    from transformers.modeling_rope_utils import RopeParameters
    from vllm.transformers_utils.configs.deepseek_v4 import DeepseekV4Config
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
    from vllm_ascend.quantization.methods.w4a8.w4a8 import (
        AscendW4A8DynamicFusedMoEMethod,
    )

    from afd_plugin.connectors.npu.async_mega.mega_layers import LayerWeights
    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        ExpertWeightBundle,
        QuantizedExpertWeights,
    )


def _refresh_ascend_fused_moe() -> None:
    """Bind native DSV4 MoE construction to the Ascend implementation."""
    # vLLM-Ascend applies this replacement during platform initialization,
    # while the DSV4 module keeps a module-level FusedMoEFactory binding.  Refresh it
    # before either AFD role constructs its local model.
    if native.current_platform.device_type == "npu":
        native.FusedMoEFactory = fused_moe.FusedMoEFactory


def _checkpoint_weight_roles(
    name: str,
    *,
    attn_owns_gate: bool = True,
    attention_shared_experts: bool = False,
) -> frozenset[str]:
    """Return the AFD owner for a DSV4 checkpoint path.

    DSV4 checkpoints use ``attn``/``ffn`` names while the Ascend runtime
    model exposes ``self_attn``/``mlp``.  The native loader performs that name
    conversion later, so filtering must understand both spellings here.

    ``attn_owns_gate`` describes whether the Attention role built a router for
    the current configuration. Handing a role a path it never registered is not
    a harmless no-op: the upstream Ascend loader indexes its parameter dict by
    name without a membership check, so it raises ``KeyError`` instead of
    skipping.
    """

    layer_path = layer_weight_path(name)
    if layer_path is None:
        return BOTH_ROLES

    _, stage, remainder = layer_path
    if stage in ("attn", "self_attn"):
        return ATTENTION_ROLE
    if stage in ("ffn", "mlp"):
        if attention_shared_experts and remainder and remainder[0] == "shared_experts":
            return ATTENTION_ROLE
        if remainder and remainder[0] == "gate":
            # Every router parameter, including the Hash id table, belongs to
            # each role that built a router: with the gate on Attention, the
            # Attention model registers ``tid2eid`` for the CAM runner's Hash
            # lookup, and the native FFN MoE registers its own copy.
            # With the gate on FFN the Attention MoE slot is parameter-free, so
            # Attention must not receive any of them.
            if attn_owns_gate:
                return BOTH_ROLES
            return FFN_ROLE
        return FFN_ROLE
    # HC parameters and any future shared layer parameters are required by
    # both role-local model instances.
    return BOTH_ROLES


class AFDDeepseekV4MoE(nn.Module):
    """Own the Attention gate and shared experts under their checkpoint names."""

    def __init__(
        self,
        *,
        config: DeepseekV2Config,
        layer_idx: int,
        prefix: str,
        vllm_config: VllmConfig,
        compute_gate_on_attention: bool,
        is_draft_layer: bool = False,
    ) -> None:
        super().__init__()
        self.gate: ReplicatedLinear | None = None
        self.shared_experts: nn.Module | None = None
        routing_args = {}
        if compute_gate_on_attention:
            routing_args = {
                "scoring_func": getattr(config, "scoring_func", "softmax"),
                "num_expert_group": int(getattr(config, "n_group", 1)),
                "topk_group": int(getattr(config, "topk_group", 1)),
            }
            # Match native DSV4's explicit shared-output reduction. Ascend keeps
            # weights TP-sharded with SP unless shared-expert DP is enabled.
            if config.n_shared_experts:
                from .deepseek_v4_shared_experts import AFDDeepseekV4SharedExperts

                self.shared_experts = AFDDeepseekV4SharedExperts(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.moe_intermediate_size
                    * config.n_shared_experts,
                    hidden_act=config.hidden_act,
                    swiglu_limit=getattr(config, "swiglu_limit", None),
                    quant_config=vllm_config.quant_config,
                    reduce_results=False,
                    is_sequence_parallel=(
                        vllm_config.parallel_config.use_sequence_parallel_moe
                    ),
                    prefix=f"{prefix}.shared_experts",
                )
            self.gate = ReplicatedLinear(
                config.hidden_size,
                config.n_routed_experts,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.gate",
            )
            self.gate.precast_fp32_weight = True
            # Match DeepseekV4MoE in Ascend 7dcdb690. Transformers may place Hash
            # MoE at nonconsecutive layers and omits the legacy count.
            if is_draft_layer:
                uses_hash = False
            else:
                mlp_layer_types = getattr(config, "mlp_layer_types", None)
                if mlp_layer_types is not None:
                    uses_hash = (
                        layer_idx < len(mlp_layer_types)
                        and mlp_layer_types[layer_idx] == "hash_moe"
                    )
                else:
                    uses_hash = layer_idx < getattr(config, "num_hash_layers", 0)
            if uses_hash:
                self.gate.tid2eid = nn.Parameter(
                    (
                        torch.arange(config.vocab_size, dtype=torch.int32).unsqueeze(1)
                        + torch.arange(config.num_experts_per_tok, dtype=torch.int32)
                    )
                    % config.n_routed_experts,
                    requires_grad=False,
                )
                self.gate.e_score_correction_bias = None
            else:
                self.gate.tid2eid = None
                self.gate.e_score_correction_bias = nn.Parameter(
                    torch.empty(config.n_routed_experts, dtype=torch.float32),
                )

        self.experts = build_expert(
            vllm_config,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            routed_scaling_factor=getattr(config, "routed_scaling_factor", 1.5),
            prefix=f"{prefix}.experts",
            **routing_args,
        )
        # DSpark uses draft-local checkpoint names and target-global CAM layer IDs.
        self.experts.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        hidden_states_fp32: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.gate is None:
            # FFN opens the IDs channel on every V4 layer, including non-Hash MoE.
            ids = local_hash_input_ids(
                input_ids=get_forward_context().input_ids
                if input_ids is None
                else input_ids,
                router_tokens=hidden_states.shape[0],
            )
            return self.experts(
                hidden_states, router_logits=hidden_states, input_ids=ids
            )

        # As in native internal routing, router_logits carries the gate input.
        gate_input = hidden_states if hidden_states_fp32 is None else hidden_states_fp32
        return self.experts(
            hidden_states,
            router_logits=gate_input,
            input_ids=input_ids,
            attention_gate=self.gate,
            shared_experts=self.shared_experts,
        )


class AFDDeepseekV4DecoderLayer(native.DeepseekV4DecoderLayer):
    """Role-local DSV4 decoder layer.

    Attention runs native HC/DSA and calls the remote runner at the MoE
    boundary. FFN workers call ``compute_ffn_output`` directly.
    """

    # Upstream source: vllm-ascend 7dcdb690caf879a17ab07382880d5773f5202e20,
    # vllm_ascend/models/deepseek_v4/model.py::DeepseekV4DecoderLayer.__init__.
    # Patch reason: allocate Attention and FFN weights only on their AFD role.
    # Patch functionality: keep target HC/SP attributes and native layer forward,
    # replacing the Attention role's MoE with a remote module.
    # Signature: matches upstream; no added parameters.
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config: DeepseekV2Config | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        is_draft_layer: bool = False,
    ) -> None:
        # ### PATCH START: initialize role-local decoder
        afd_config = parse_afd_config(vllm_config, validate=False)
        nn.Module.__init__(self)
        # ### PATCH END: initialize role-local decoder

        if config is None:
            config = vllm_config.model_config.hf_config
        # vLLM #61392 folded `compress_ratios` into `layer_types`; the
        # Ascend helpers and the KV-store metadata still index the legacy
        # field, so restore it.
        if getattr(config, "compress_ratios", None) is None:
            # `vllm.transformers_utils.deepseek_v4_utils` only exists on
            # main (added by #61392), so keep the import lazy.
            from vllm.transformers_utils.deepseek_v4_utils import (
                get_compress_ratios,
            )

            compress_ratios = get_compress_ratios(config)
            if compress_ratios:
                config.compress_ratios = list(compress_ratios)
        # ### PATCH START: AFD decoder metadata
        self.vllm_config = vllm_config
        self.config = config
        self.afd_role = afd_config.role
        self.compute_gate_on_attention = bool(afd_config.compute_gate_on_attention)
        # Which wire protocol this layer expects, decided from the configuration.
        # The payload only validates that expectation; it must not pick the path,
        # because a missing or mixed payload would otherwise silently reroute.
        self.uses_external_routing = bool(
            afd_config.compute_gate_on_attention
            and afd_config.connector == CAMP2P_CONNECTOR
        )
        self.is_moe_layer = True
        # ### PATCH END: AFD decoder metadata
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        # Both supported lanes accept flat and per-group checkpoint RoPE dicts.
        # Use compressor (CSA/HCA) YaRN values when the nested group is present.
        yarn_rope_parameters = cast("RopeParameters", config.rope_parameters)
        compress_rope_parameters = yarn_rope_parameters.get("compress")
        if isinstance(compress_rope_parameters, dict):
            yarn_rope_parameters = cast("RopeParameters", compress_rope_parameters)
        max_position_embeddings = yarn_rope_parameters.get(
            "original_max_position_embeddings",
            cast("DeepseekV2Config | DeepseekV4Config", config).max_position_embeddings,
        )
        # DecoderLayers are created with `native.make_layers` which passes the prefix
        # with the layer's index.
        layer_idx = int(prefix.split(sep=".")[-1])
        # ### PATCH START: distinguish CAM IDs from native draft checkpoint names
        self.layer_idx = (
            config.num_hidden_layers + layer_idx if is_draft_layer else layer_idx
        )
        # ### PATCH END: distinguish CAM IDs from native draft checkpoint names
        self.norm_eps = config.rms_norm_eps
        self.use_sequence_parallel_moe = parallel_config.use_sequence_parallel_moe

        # ### PATCH START: role-local Attention and remote experts
        self.mlp: AFDDeepseekV4MoE | native.DeepseekV4MoE
        if afd_config.role == "attention":
            self.self_attn = native.DeepseekV4Attention(
                vllm_config=vllm_config,
                config=config,
                max_position_embeddings=max_position_embeddings,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                topk_indices_buffer=topk_indices_buffer,
                reduce_results=not self.use_sequence_parallel_moe,
            )
            self.mlp = AFDDeepseekV4MoE(
                config=config,
                layer_idx=self.layer_idx,
                prefix=f"{prefix}.mlp",
                vllm_config=vllm_config,
                compute_gate_on_attention=self.compute_gate_on_attention,
                is_draft_layer=is_draft_layer,
            )
        elif afd_config.role == "ffn":
            self.self_attn = native.PPMissingLayer()
            _refresh_ascend_fused_moe()
            moe_config = config
            if self.compute_gate_on_attention:
                # The shared experts live wherever the router lives, because they
                # run in the same window as the gate. That is true for either
                # connector, not just for the async one.
                moe_config = copy(config)
                # HF validates this public field as int, but pinned native
                # MoE uses only None to omit shared construction (0 builds a
                # zero-width MLP). Keep the original model config unchanged.
                object.__setattr__(moe_config, "n_shared_experts", None)
            make_moe = native.DeepseekV4MoE
            if afd_config.ep_rank_offset is not None:
                # Load the Ascend parameter owner only inside the FFN worker.
                from .deepseek_v4_cam_shard import build_cam_sharded_moe

                make_moe = partial(
                    build_cam_sharded_moe,
                    ffn_rank=resolve_role_rank(vllm_config, afd_config),
                    ffn_size=afd_config.num_ffn_ranks,
                )
            self.mlp = make_moe(
                config=moe_config,
                parallel_config=parallel_config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                is_draft_layer=is_draft_layer,
            )
        else:  # pragma: no cover - parse_afd_config validates role values.
            raise ValueError(f"Unsupported AFD role: {afd_config.role!r}")

        # ### PATCH END: role-local Attention and remote experts
        # The external-routing component is built here, while a vLLM config context
        # exists, so the first forward onto MC2 never constructs a comm.
        self.afd_external_routing_moe = None
        # Synchronous external routing only: the async CAM connector keeps its own
        # FFN path, even though it also computes the gate on the Attention side.
        if (
            self.uses_external_routing
            and afd_config.role == "ffn"
            and isinstance(self.mlp, native.DeepseekV4MoE)
        ):
            from afd_plugin.model_executor.models.npu import (
                deepseek_v4_external_routing_moe as external_routing_moe,
            )

            self.afd_external_routing_moe = external_routing_moe.AFDExternalRoutingMoE(
                self.mlp.experts.routed_experts,
            )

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

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        *,
        group_list: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        activation_scale: torch.Tensor | None = None,
        **_: Any,
    ) -> torch.Tensor:
        if not isinstance(self.mlp, native.DeepseekV4MoE):
            raise RuntimeError(
                "DSV4 compute_ffn_output requires the FFN role to own the MoE"
            )
        # The configuration decides which protocol this layer speaks; the payload
        # only has to satisfy it. Letting the payload choose would turn a missing or
        # mixed payload into a silent reroute to a different computation.
        routing_payload_present = topk_ids is not None or topk_weights is not None

        if self.uses_external_routing:
            # CAM dispatch data belongs to the async connector. Keep rejecting it
            # instead of letting ``**_`` absorb it silently: a layer speaks one
            # protocol, and a mixed payload would otherwise run half-initialized.
            if group_list is not None:
                raise RuntimeError(
                    "DSV4 sync external routing received CAM dispatch data as well; "
                    "a layer speaks one protocol",
                )
            if topk_ids is None or topk_weights is None:
                raise RuntimeError(
                    "DSV4 sync external routing requires both topk_ids and "
                    f"topk_weights; got ids={topk_ids is not None}, "
                    f"weights={topk_weights is not None}",
                )
            return self._compute_external_routing_ffn(
                hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                activation_scale=activation_scale,
            )

        # The async CAM FFN runs through the layered executor upstream; this method
        # only serves the synchronous external-routing path and the target-hash MoE.
        if self.compute_gate_on_attention:
            raise RuntimeError("Async CAM FFN requires the layered executor")
        if routing_payload_present:
            raise RuntimeError(
                "DSV4 gate-on-FFN received Attention-side routing; the FFN side owns "
                "the gate for this configuration and must compute it itself",
            )
        # Target Hash MoE takes explicit token IDs from the CAM transfer.
        return self.mlp(hidden_states, input_ids=get_forward_context().input_ids)

    def _compute_external_routing_ffn(
        self,
        hidden_states: torch.Tensor,
        *,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        activation_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the FFN on routing the Attention side computed.

        Mirrors ``AscendRoutedExperts.forward`` from the pinned vLLM-Ascend tag, with
        two differences: the top-k comes from the transport instead of a local gate,
        and both the padding/gathering of the routing and the scale it carries are
        supplied by the AFD prepare stage.

        Routed scaling needs no separate step here. The Attention-side selector folds
        ``routed_scaling_factor`` into ``topk_weights``, and ``apply`` consumes those
        weights directly in the token combine, so the factor is applied exactly once.
        Applying it again here would scale the routed output a second time.

        Both ALLGATHER and MC2 are wired. They share this flow because both AFD prepare
        implementations pad the routing, and MC2's additionally splits it for the TP
        sharding before returning the aligned routing. What differs is only whether
        finalize reduces across ranks.

        Any other communication method is rejected rather than silently taking one of
        these routes.
        """

        component = self.afd_external_routing_moe
        assert component is not None, "external routing component was not built at init"
        return component.forward(
            hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation_scale=activation_scale,
        )


@native.support_torch_compile
class AFDDeepseekV4Model(native.DeepseekV4Model):
    """DSV4 model with role-local Attention/FFN allocations."""

    fall_back_to_pt_during_load = False

    # Upstream source: vllm-ascend 7dcdb690caf879a17ab07382880d5773f5202e20,
    # vllm_ascend/models/deepseek_v4/model.py::DeepseekV4Model.__init__.
    # Patch reason: construct role-local decoder layers and retain AFD metadata.
    # Patch functionality: initialize the target SP/PP/HC/MTP model contract
    # without allocating the native unsplit model through super().__init__.
    # Signature: matches upstream; no added parameters.
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # ### PATCH START: initialize role-local model
        afd_config = parse_afd_config(vllm_config, validate=False)
        if (
            afd_config.connector in (AFD_ASYNC_CONNECTOR, MEGA_CONNECTOR)
            and not afd_config.compute_gate_on_attention
        ):
            raise ValueError(
                "DSV4 CAMAsyncAFDConnector requires compute_gate_on_attention=true",
            )
        _refresh_ascend_fused_moe()
        nn.Module.__init__(self)
        # ### PATCH END: initialize role-local model

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        # ### PATCH START: AFD model metadata
        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config
        self.afd_config = afd_config
        self.hidden_size = config.hidden_size
        if (
            afd_config.connector == AFD_ASYNC_CONNECTOR
            and afd_config.is_attention_server
            and uses_afd_async_registered_buffers()
            and int(afd_config.connector_extra_config.get("dynamicQuant", 0)) == 0
        ):
            from vllm.transformers_utils.deepseek_v4_utils import get_compress_ratios

            load_afd_async_attention_extension(indexed=4 in get_compress_ratios(config))
        # ### PATCH END: AFD model metadata
        self.config = config
        self.device = native.current_platform.device_type
        self.use_sequence_parallel_moe = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )

        self.vocab_size = config.vocab_size
        self.is_v32 = hasattr(config, "index_topk")
        # ### PATCH START: Attention-owned index buffer
        if self.is_v32 and afd_config.role == "attention":
            topk_tokens = config.index_topk
            topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                topk_tokens,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            topk_indices_buffer = None

        # ### PATCH END: Attention-owned index buffer

        # Expose at model level so spec_decode/llm_base_proposer can share
        # this buffer with the MTP draft via attribute replacement.
        self.topk_indices_buffer = topk_indices_buffer

        if native.get_pp_group().is_first_rank:
            self.embed_tokens = native.VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = native.PPMissingLayer()
        # ### PATCH START: role-local decoder factory
        self.start_layer, self.end_layer, self.layers = native.make_layers(
            config.num_hidden_layers,
            lambda prefix: AFDDeepseekV4DecoderLayer(
                vllm_config, prefix, topk_indices_buffer=topk_indices_buffer
            ),
            prefix=f"{prefix}.layers",
        )
        # ### PATCH END: role-local decoder factory

        # Decoder layers run in order, so their OTP collectives can reuse the
        # same address-stable scratch storage during profiling and graph replay.
        self._oproj_buffer_pool = native.OProjBufferPool()
        for layer in self.layers:
            if isinstance(layer, native.DeepseekV4DecoderLayer):
                # ### PATCH START: FFN has no Attention implementation
                if layer.afd_role != "attention":
                    continue
                # ### PATCH END: FFN has no Attention implementation
                impl = layer.self_attn.dsa_attn.dsa_attn.impl
                if not isinstance(impl, native.AscendDSAImpl):
                    continue
                impl._oproj_buffer_pool = self._oproj_buffer_pool
                impl.reserve_oproj_buffers(
                    torch.device(self.device), vllm_config.model_config.dtype
                )

        if native.get_pp_group().is_last_rank:
            self.norm = native.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = native.PPMissingLayer()

        def make_empty_intermediate_tensors(
            batch_size: int,
            dtype: torch.dtype,
            device: torch.device,
        ) -> IntermediateTensors:
            return IntermediateTensors(
                {
                    "hidden_states": torch.zeros(
                        (batch_size, self.hc_mult, config.hidden_size),
                        dtype=dtype,
                        device=device,
                    ),
                }
            )

        self.make_empty_intermediate_tensors = (
            native.make_pp_empty_intermediate_tensors(
                self,
                make_empty_intermediate_tensors,
            )
        )

        self.norm_eps = config.rms_norm_eps
        self.hc_eps = config.hc_eps
        self.hc_mult = hc_mult = config.hc_mult
        hc_dim = hc_mult * config.hidden_size

        self.hc_head_fn = nn.Parameter(
            torch.empty(hc_mult, hc_dim, dtype=torch.float32)
        )
        self.hc_head_base = nn.Parameter(torch.empty(hc_mult, dtype=torch.float32))
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=torch.float32))
        self.hc_norm = native.RMSNorm(
            hc_dim, eps=config.rms_norm_eps, has_weight=False, dtype=torch.float32
        )

        # Pre-hc_head residual stream buffer for the speculative draft
        # (MTP / DSpark / DFlash). Only needed when the decoder consumes
        # target-model hidden states; allocating it unconditionally would
        # permanently cost max_num_batched_tokens * hc_dim per rank.
        # Aligned with upstream DeepSeekV4 (see vllm PR #50312).
        spec_config = vllm_config.speculative_config
        self._mtp_hidden_buffer: torch.Tensor | None = None
        if (
            native.get_pp_group().is_last_rank
            and spec_config is not None
            and (spec_config.use_eagle() or spec_config.uses_draft_model())
        ):
            # Bind the buffer before compilation: lazy allocation in forward
            # can leave FULL graph replay writing a different tensor from the
            # model-owned residual restored for the replicated PCP draft.
            self._mtp_hidden_buffer = torch.empty(
                (vllm_config.scheduler_config.max_num_batched_tokens, hc_dim),
                # ModelConfig.__post_init__ already resolves the model dtype.
                dtype=cast(torch.dtype, vllm_config.model_config.dtype),
                device=self.device,
            )

        # ### PATCH START: AFD model introspection
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        # ### PATCH END: AFD model introspection

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.layers[layer_idx].compute_ffn_output(hidden_states, **kwargs)

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer.layer_idx
            for layer in self.layers
            if isinstance(layer, AFDDeepseekV4DecoderLayer)
            and isinstance(layer.mlp, native.DeepseekV4MoE)
        )

    def get_experts_routing_spec(
        self,
        layer_idx: int,
    ) -> AFDExpertRoutingSpec:
        layer = self.layers[layer_idx]
        if not isinstance(layer.mlp, native.DeepseekV4MoE):
            raise RuntimeError("DSV4 layer does not own a native MoE")
        gate = layer.mlp.gate
        return AFDExpertRoutingSpec(
            router_logits_width=int(layer.mlp.n_routed_experts),
            router_logits_dtype=gate.out_dtype or gate.weight.dtype,
        )

    def compute_experts_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "DSV4 AFD never returns gate outputs through this method. "
            "The Attention CAM runner sends top-k routes directly."
        )


class AFDDeepseekV4ForCausalLM(native.AscendDeepseekV4ForCausalLM):
    """Ascend DSV4 causal LM wrapper for AFD."""

    model_cls = AFDDeepseekV4Model

    # DSV4 Hash layers route by token identity. The FFN role does not hold
    # input_ids, so the connector must transport them and the FFN runner
    # installs them in the forward context before the FFN compute.
    afd_requires_input_ids = True

    # The wire slot carries either token ids or Attention-side routing, never both.
    # When the router lives on Attention with the sync connector, the FFN side needs
    # the routing instead of the ids, and the runner must ask for it by name.
    afd_requires_attention_routing = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        self.afd_config = parse_afd_config(vllm_config, validate=False)
        self.afd_role = self.afd_config.role
        # Per-instance, because the same model class serves both connectors and the
        # async CAM shell carries its routing inside its own dispatch payload.
        self.afd_requires_attention_routing = bool(
            self.afd_config.compute_gate_on_attention
            and self.afd_config.connector == CAMP2P_CONNECTOR
        )
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    # vLLM 62d4bc3c model_loader/weight_utils.py invokes this hook after quant
    # finalize. AFD's CAM GMM path still needs the scale that native MegaMoE drops.
    def process_weights_after_loading(self) -> None:
        # ### PATCH START: retain FFN gate-on-A W8A8 scales after quant finalize
        if (
            native.current_platform.device_type != "npu"
            or self.afd_role != "ffn"
            or not self.afd_config.compute_gate_on_attention
        ):
            return
        from vllm_ascend.quantization.quant_type import QuantType

        for module in self.model.layers:
            layer = cast(AFDDeepseekV4DecoderLayer, module)
            if not layer.is_moe_layer:
                continue
            experts = cast("AscendMoERunner", layer.mlp.experts)
            if experts.quant_type != QuantType.W8A8:
                continue
            owner = cast("AscendRoutedExperts", experts.routed_experts)
            if owner.dynamic_eplb or "w13_weight_scale_fp32" in owner.__dict__:
                continue
            owner.w13_weight_scale_fp32 = cast(
                torch.Tensor, owner.w13_weight_scale
            ).data.to(torch.float32)
        # ### PATCH END: retain FFN gate-on-A W8A8 scales after quant finalize

    def get_mega_expert_weights(self, rank: int) -> dict[int, "LayerWeights"]:
        from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (
            extract_mega_expert_weights,
        )

        return extract_mega_expert_weights(
            self.model.layers,
            rank,
            self.config.hidden_size,
            self.config.moe_intermediate_size,
        )

    def get_quantized_expert_weights(
        self,
    ) -> "tuple[list[QuantizedExpertWeights], str]":
        return _extract_quantized_expert_weights(self.model.layers)

    def get_mxfp_expert_layers(self) -> dict[int, native.DeepseekV4MoE]:
        """Return the FFN-owned MoEs using their negotiated wire layer IDs."""
        return {
            layer.layer_idx: layer.mlp
            for layer in self.model.layers
            if isinstance(layer, AFDDeepseekV4DecoderLayer)
            and isinstance(layer.mlp, native.DeepseekV4MoE)
        }

    def get_ffn_layer_id_limit(self) -> int:
        """Return model-wide depth, independently of local pipeline slots."""
        return self.config.num_hidden_layers

    def get_expert_weight_bundles(self) -> "dict[int, ExpertWeightBundle]":
        """Export loaded routed experts as backend-agnostic bundles.

        AFD owns this export: the bundle carries tensors plus MoE semantics
        (activation, SwiGLU limits, routing scale, expert count) so compute
        backends never need to understand DeepSeek model internals. Per-layer
        export raises on unsupported weight formats; cross-layer homogeneity
        is validated by the consuming backend, which sees Target and Draft
        layers together.
        """
        from afd_plugin.model_executor.ffn.npu.expert_weights import (
            expert_weight_bundle,
        )

        return {
            layer.layer_idx: expert_weight_bundle(
                layer.layer_idx,
                layer.mlp,
                routed_scaling_factor=layer.routed_scaling_factor,
            )
            for layer in self.model.layers
            if isinstance(layer, AFDDeepseekV4DecoderLayer)
            and isinstance(layer.mlp, native.DeepseekV4MoE)
        }

    def release_expert_weight_layers(self, layers: tuple[int, ...]) -> None:
        """Withdraw routed tensors after a backend owns an independent copy."""
        from afd_plugin.model_executor.ffn.npu.expert_weights import (
            release_routed_expert_weights,
        )

        release_routed_expert_weights(
            layers,
            {
                layer: moe.experts.routed_experts
                for layer, moe in self.get_mxfp_expert_layers().items()
            },
        )

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.model.compute_ffn_output(hidden_states, layer_idx, **kwargs)

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return self.model.get_experts_layer_indices()

    def get_experts_routing_spec(
        self,
        layer_idx: int,
    ) -> AFDExpertRoutingSpec:
        return self.model.get_experts_routing_spec(layer_idx)

    def compute_experts_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.compute_experts_output(
            hidden_states,
            layer_idx,
            router_logits,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Only the gate-on-Attention configuration gives Attention a router; with
        # the gate on FFN its MoE slot is a parameter-free transfer shell.
        # Shared experts follow the router on both Async CAM and sync paths.
        role_weights = filter_role_weights(
            weights,
            role=self.afd_role,
            classify=partial(
                _checkpoint_weight_roles,
                attn_owns_gate=bool(self.afd_config.compute_gate_on_attention),
                attention_shared_experts=bool(
                    self.afd_config.compute_gate_on_attention
                ),
            ),
        )
        return super().load_weights(role_weights)


def _extract_quantized_expert_weights(
    layers: Iterable[AFDDeepseekV4DecoderLayer],
) -> "tuple[list[QuantizedExpertWeights], str]":
    """Expose loaded DeepSeek V4 routed-expert weights to Async CAM compute."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm_ascend.quantization.quant_type import QuantType

    from afd_plugin.model_executor.ffn.npu.expert_weights import QuantizedExpertWeights

    layers = [layer for layer in layers if layer.is_moe_layer]
    # Only the FFN role exposes loaded experts; Ascend's factory returns its
    # runner while the routed container retains parameter ownership.
    quant_types = {
        cast("AscendMoERunner", layer.mlp.experts).quant_type for layer in layers
    }
    if quant_types not in ({QuantType.W4A8}, {QuantType.W8A8}):
        return [], f"requires homogeneous W4A8 or W8A8 quantization: {quant_types}"
    is_w4a8 = quant_types == {QuantType.W4A8}
    weights = []
    for layer in layers:
        moe = cast("native.DeepseekV4MoE", layer.mlp)
        experts = cast("AscendMoERunner", moe.experts)
        owner = cast("AscendRoutedExperts", experts.routed_experts)
        if owner.dynamic_eplb:
            raise ValueError(
                f"layered GMM layer {layer.layer_idx}: dynamic EPLB is unsupported"
            )
        if experts.activation != MoEActivation.SILU:
            raise ValueError(
                f"layered GMM layer {layer.layer_idx}: requires SiLU activation"
            )
        if experts._shared_experts is not None:
            raise ValueError(
                f"layered GMM layer {layer.layer_idx}: "
                "shared experts must run on Attention"
            )
        required_parameters: tuple[str, ...] = (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        )
        if is_w4a8:
            required_parameters += ("w13_scale_bias", "w2_scale_bias")
        for name in required_parameters:
            if owner._parameters.get(name) is None:
                raise ValueError(
                    f"layered GMM layer {layer.layer_idx}: missing loaded {name}"
                )
        weights.append(
            QuantizedExpertWeights(
                layer_idx=layer.layer_idx,
                # The presence checks above establish these dynamically
                # registered parameters as loaded tensors on the routed owner.
                w13=cast(torch.Tensor, owner.w13_weight),
                w2=cast(torch.Tensor, owner.w2_weight),
                w13_scale=cast(
                    torch.Tensor,
                    owner.w13_weight_scale if is_w4a8 else owner.w13_weight_scale_fp32,
                ),
                w2_scale=cast(torch.Tensor, owner.w2_weight_scale),
                w13_bias=cast(torch.Tensor, owner.w13_scale_bias) if is_w4a8 else None,
                w2_bias=cast(torch.Tensor, owner.w2_scale_bias) if is_w4a8 else None,
                per_channel=not is_w4a8
                or cast(
                    "AscendW4A8DynamicFusedMoEMethod",
                    cast("AscendFusedMoEMethod", owner.quant_method).quant_method,
                ).is_per_channel_weight,
                swiglu_limit=float(cast("float | None", moe.swiglu_limit) or 0.0),
                # DSV4 already applies routed scaling in Attention top-k.
                routed_scaling_factor=1.0,
                quantization="W4A8" if is_w4a8 else "W8A8",
            )
        )
    # One layered call shares static geometry, quantization, and scaling
    # across every selectable layer; incompatible layers are unsupported.
    if any(weight.signature() != weights[0].signature() for weight in weights):
        return [], "heterogeneous expert geometry, quantization or model semantics"
    return weights, ""


__all__ = [
    "AFDDeepseekV4DecoderLayer",
    "AFDDeepseekV4ForCausalLM",
    "AFDDeepseekV4Model",
]
