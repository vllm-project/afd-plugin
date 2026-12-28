# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Connector-independent remote dense/MoE proxies and Attention-side MoE
runners; no concrete model imports."""

from __future__ import annotations

import importlib
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Protocol

import torch
from torch import nn
from vllm.config import ParallelConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform

from afd_plugin.config import parse_afd_config
from afd_plugin.connectors import (
    AFDConnectorFactory,
    AFDForwardContextMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
)
from afd_plugin.forward_context import get_afd_metadata_from_forward_context
from afd_plugin.v1.worker.dbo import maybe_apply_dbo_yield

UNROUTED_EXPERT_ID = -1


def _unroute_tp_padding(topk_ids: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Route the padding rows of this TP rank's ``sequence_parallel_chunk``
    slice of ``num_tokens`` tokens to ``UNROUTED_EXPERT_ID``."""
    local_tokens = topk_ids.shape[0]
    token_index = get_tensor_model_parallel_rank() * local_tokens
    token_index = token_index + torch.arange(local_tokens, device=topk_ids.device)
    return topk_ids.masked_fill(
        (token_index >= num_tokens).unsqueeze(1), UNROUTED_EXPERT_ID
    )


def _current_afd_metadata() -> AFDForwardContextMetadata:
    afd_metadata = get_afd_metadata_from_forward_context()
    if afd_metadata is None:
        raise RuntimeError("remote FFN transfer requires AFD forward metadata")
    return afd_metadata


def _current_stage_idx(afd_metadata: AFDForwardContextMetadata) -> int:
    forward_context = get_forward_context()
    return int(getattr(forward_context, "ubatch_idx", afd_metadata.stage_idx))


def _stage_num_tokens(afd_metadata: AFDForwardContextMetadata, stage_idx: int) -> int:
    """This stage's token count before any TP split, padding included. A
    native microbatch's metadata holds only its own stage's length."""
    tokens_lens = afd_metadata.tokens_lens
    return int(tokens_lens[0] if len(tokens_lens) == 1 else tokens_lens[stage_idx])


def _send_attention_output(
    afd_metadata: AFDForwardContextMetadata,
    hidden_states: torch.Tensor,
    *,
    layer_idx: int,
    **send_kwargs: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> int:
    """Send a layer's Attention output to the FFN role; return the stage to
    receive."""
    stage_idx = _current_stage_idx(afd_metadata)
    afd_metadata.stage_idx = stage_idx
    metadata = AFDTransferMetadata.create_attention_metadata(
        layer_idx=layer_idx,
        stage_idx=stage_idx,
        seq_len=int(hidden_states.shape[0]),
    )
    context = AFDTransferContext(metadata=metadata)
    afd_metadata.connector.send_attn_output(
        hidden_states,
        context,
        **send_kwargs,
    )
    return stage_idx


class RemoteFFNProxy(nn.Module):
    """FFN stage executed through the AFD connector.

    The proxy is parameter-free: it sends the hidden states and the FFN role
    runs the complete MLP or MoE block.
    """

    def __init__(self, *, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._send_and_receive(hidden_states)

    def _send_and_receive(
        self,
        hidden_states: torch.Tensor,
        **send_kwargs: torch.Tensor,
    ) -> torch.Tensor:
        stage_idx = self._send(hidden_states, **send_kwargs)
        hidden_states = maybe_apply_dbo_yield(
            hidden_states,
            role="attention",
        )
        return self._receive(hidden_states, stage_idx)

    def _send(
        self,
        hidden_states: torch.Tensor,
        **send_kwargs: torch.Tensor,
    ) -> int:
        """Send this layer's Attention output; return the stage to receive."""
        return _send_attention_output(
            self._afd_metadata(),
            hidden_states,
            layer_idx=self.layer_idx,
            **send_kwargs,
        )

    def _receive(self, hidden_states: torch.Tensor, stage_idx: int) -> torch.Tensor:
        """Receive the FFN output; a connector may write it into
        ``hidden_states``."""
        return self._afd_metadata().connector.recv_ffn_output(
            ref_tensor=hidden_states,
            ubatch_idx=stage_idx,
        )

    @staticmethod
    def _afd_metadata() -> AFDForwardContextMetadata:
        """Overridable: a model's proxy may raise its own missing-context
        error."""
        return _current_afd_metadata()


class AFDRemoteMoEMethod(FusedMoEMethodBase):
    """Native MoE method lifecycle without local expert weights or kernels.

    ``apply`` runs the routed experts on the FFN role: vLLM's runner calls it
    with the top-k routes it selected (DeepEP M2N). With Attention TP > 1 the
    native MoE block gives each TP rank its ``sequence_parallel_chunk`` slice;
    the padding rows of that slice are sent with ``UNROUTED_EXPERT_ID`` and
    reach no FFN rank. ``apply_monolithic`` keeps the base
    ``NotImplementedError``.
    """

    def __init__(self, moe: FusedMoEConfig, *, layer_idx: int, tp_size: int) -> None:
        super().__init__(moe)
        self.layer_idx = layer_idx
        self.tp_size = tp_size

    @property
    def mk_can_overlap_shared_experts(self) -> bool:
        # apply runs the shared experts while the routes are in flight.
        return True

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """Allocate nothing: the FFN role owns the expert weights."""

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return None

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        # No local kernel or all2all buffer needs aligned sizes, so the
        # runner's FusedMoEConfig keeps the model's dimensions.
        return hidden_size, intermediate_size_per_partition

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """Dispatch the routes to the FFN role's routed experts and return
        their combined output."""
        afd_metadata = _current_afd_metadata()
        if self.tp_size > 1:
            num_tokens = _stage_num_tokens(
                afd_metadata, _current_stage_idx(afd_metadata)
            )
            topk_ids = _unroute_tp_padding(topk_ids, num_tokens)
        stage_idx = _send_attention_output(
            afd_metadata,
            x,
            layer_idx=self.layer_idx,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        if shared_experts is not None:
            assert shared_experts_input is not None
            shared_experts(
                shared_experts_input,
                SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
            )
        x = maybe_apply_dbo_yield(x, role="attention")
        # Combine writes into ref_tensor, and vLLM's MoE op declares that it
        # does not mutate its inputs, so combine into a new tensor, not x.
        return _current_afd_metadata().connector.recv_ffn_output(
            ref_tensor=torch.empty_like(x),
            ubatch_idx=stage_idx,
        )


class AFDRemoteRoutedExperts(RoutedExperts):
    """Native routed-experts descriptor that allocates no expert parameters."""

    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        return AFDRemoteMoEMethod(
            moe_config,
            layer_idx=extract_layer_index(prefix),
            tp_size=get_current_vllm_config().parallel_config.tensor_parallel_size,
        )


class AFDRoutedExpertsMoERunner(MoERunner):
    """vLLM's MoE runner for a connector whose routed experts send the routes
    (DeepEP M2N); see ``AFDRemoteMoEMethod``.

    ``apply`` stores the shared experts' output and yields to the other
    microbatch before the runner reads it, so each microbatch needs its own
    output slot. vLLM picks the slot per microbatch only when its runner gets
    ``enable_dbo``, but AFD also runs two microbatches with ``--ubatch-size 2``
    alone. Pass ``enable_dbo`` whenever vLLM microbatches; vLLM 0.36 reads the
    runner's ``enable_dbo`` only to pick that slot.
    """

    def __init__(self, *args: Any, enable_dbo: bool = False, **kwargs: Any) -> None:
        use_ubatching = get_current_vllm_config().parallel_config.use_ubatching
        super().__init__(*args, enable_dbo=enable_dbo or use_ubatching, **kwargs)


class AFDRemoteMoERunner(MoERunner):
    """Native MoE runner whose experts run on the FFN role.

    The runner keeps the native layer registration but runs no local routing
    or expert kernel: it sends this layer's hidden states through the AFD
    connector, yields for DBO, and returns the FFN output. Without a gate,
    the FFN role runs its native internal-router MoE. When the runner holds
    the model's gate (``compute_gate_on_attention``), it applies the gate as
    native ``MoERunner._forward_impl`` does, ignoring its ``router_logits``
    argument, and sends the logits with the hidden states; the FFN role runs
    its external-router experts. The runner sends ``input_ids`` when the
    native block passes them.
    """

    def __init__(
        self,
        layer_name: str,
        moe_config: FusedMoEConfig,
        router: FusedMoERouter,
        routed_experts: RoutedExperts,
        enable_dbo: bool = False,
        gate: nn.Module | None = None,
        shared_experts: nn.Module | None = None,
        shared_expert_gate: nn.Module | None = None,
        routed_input_transform: nn.Module | None = None,
        routed_output_transform: nn.Module | None = None,
        routed_scaling_factor: float = 1.0,
        routed_scale_mode: RoutedScaleMode = RoutedScaleMode.ROUTER,
    ) -> None:
        super().__init__(
            layer_name=layer_name,
            moe_config=moe_config,
            router=router,
            routed_experts=routed_experts,
            enable_dbo=enable_dbo,
            gate=gate,
            shared_experts=shared_experts,
            shared_expert_gate=shared_expert_gate,
            routed_input_transform=routed_input_transform,
            routed_output_transform=routed_output_transform,
            routed_scaling_factor=routed_scaling_factor,
            routed_scale_mode=routed_scale_mode,
        )
        # The native layer name carries the decoder layer index. Parse it
        # once: forward may be traced by torch.compile.
        self.layer_idx: int = self.layer_id

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if shared_experts_input is not None:
            raise NotImplementedError(
                "Attention remote MoE has no local shared experts",
            )
        send_kwargs: dict[str, torch.Tensor] = {}
        if input_ids is not None:
            # A hash-routed model (DeepSeek V4): the FFN role's router needs
            # the token ids.
            send_kwargs["input_ids"] = input_ids
        if self.gate is not None:
            router_logits, _ = self.gate(hidden_states)
            send_kwargs["router_logits"] = router_logits
        stage_idx = _send_attention_output(
            _current_afd_metadata(),
            hidden_states,
            layer_idx=self.layer_idx,
            **send_kwargs,
        )
        hidden_states = maybe_apply_dbo_yield(hidden_states, role="attention")
        return _current_afd_metadata().connector.recv_ffn_output(
            ref_tensor=hidden_states,
            ubatch_idx=stage_idx,
        )


# Native FusedMoEFactory arguments that build_expert() sets itself; callers
# forwarding a native block's arguments drop them.
BUILD_EXPERT_FIXED_ARGS = (
    "quant_config",
    "enable_eplb",
    "num_redundant_experts",
    "is_sequence_parallel",
)
# Serializes use_remote_experts_factory(); reentrant, so a nested swap raises.
FACTORY_SWAP_LOCK = threading.RLock()


class _NativeMoEModel(Protocol):
    """A vLLM model module whose MoE block calls the module's FusedMoEFactory."""

    __name__: str
    FusedMoEFactory: Callable[..., MoERunner]


@contextmanager
def use_remote_experts_factory(
    native_model: _NativeMoEModel,
    remote_experts: Callable[..., MoERunner],
) -> Iterator[None]:
    """Send this thread's ``native_model.FusedMoEFactory`` calls to
    ``remote_experts`` while the ``with`` block builds an Attention MoE block
    (RFC #630, option B). A lock is held until vLLM's factory is restored, also
    on error. Other threads keep vLLM's factory; an already replaced one raises.
    """
    with FACTORY_SWAP_LOCK:
        native_factory = native_model.FusedMoEFactory
        if native_factory is not fused_moe.FusedMoEFactory:
            raise RuntimeError(
                f"{native_model.__name__}.FusedMoEFactory is already replaced"
            )
        owner = threading.get_ident()

        def factory(**kwargs: Any) -> MoERunner:
            if threading.get_ident() != owner:
                return native_factory(**kwargs)
            return remote_experts(**kwargs)

        native_model.FusedMoEFactory = factory
        try:
            yield
        finally:
            native_model.FusedMoEFactory = native_factory


class TokenSplitMoEParallelConfig:
    """vLLM's parallel config with the MoE token split on.

    The GPU validator rejects ``use_sequence_parallel_moe``, so vLLM never
    splits Attention's tokens itself. Under DeepEP M2N at Attention TP > 1,
    each TP rank sends only its slice of the tokens, so the block splits them
    and, as vLLM does then, builds the shared experts unsplit.
    """

    use_sequence_parallel_moe = True

    def __init__(self, parallel_config: ParallelConfig) -> None:
        self._parallel_config = parallel_config

    def __getattr__(self, name: str) -> Any:
        # Every other field is vLLM's.
        return getattr(self._parallel_config, name)


def build_expert(
    vllm_config: VllmConfig,
    *,
    gate: nn.Module | None,
    shared_experts: nn.Module | None = None,
    routed_scale_mode: RoutedScaleMode = RoutedScaleMode.OUTPUT_FP16_GUARD,
    model_computes_router_logits: bool = False,
    **moe_kwargs: Any,
) -> MoERunner:
    """Build an Attention-role MoE ``experts`` module through native
    ``FusedMoEFactory``.

    ``moe_kwargs`` are the native model's ``FusedMoEFactory`` arguments. Pass
    the model's gate exactly when ``compute_gate_on_attention`` is set; the
    runner then applies it. A model whose native block computes the router
    logits itself and passes them to the runner (Gemma 4, under DeepEP M2N)
    sets ``model_computes_router_logits`` and passes no gate: the runner
    routes from those logits. That needs ``compute_gate_on_attention`` and a
    connector whose runner routes on Attention. Pass the shared experts when
    Attention runs them (DeepEP M2N). By default vLLM's runner scales the
    combined routed output, as native DeepSeek-V2 does; a model whose router
    scales the top-k weights passes ``routed_scale_mode=RoutedScaleMode.ROUTER``.
    The configured connector's registration names the runner class, imported
    here. This function fixes the arguments that describe local experts: the
    runner registers like a native MoE layer but allocates no expert weights
    and runs no expert kernel.
    """
    afd_config = parse_afd_config(vllm_config, validate=False)
    device_type = current_platform.device_type
    runner_path = AFDConnectorFactory.get_attention_moe_runner(
        afd_config.connector, device_type
    )
    if runner_path is None:
        placement = (device_type, afd_config.connector)
        raise ValueError(
            f"unsupported Attention remote MoE configuration: {placement!r}",
        )
    runner_module, runner_class = runner_path
    runner_cls = getattr(importlib.import_module(runner_module), runner_class)
    takes_gate = (
        afd_config.compute_gate_on_attention and not model_computes_router_logits
    )
    if (gate is not None) != takes_gate:
        raise ValueError(
            "Attention remote MoE takes the model's gate if and only if "
            "compute_gate_on_attention is set and the model does not compute "
            "its own router logits",
        )
    # Only vLLM's routing runner reads the model's logits. The P2P runner
    # sends the experts' input, or its own gate's logits, so the FFN role
    # would route from the wrong tensor.
    if model_computes_router_logits and not (
        afd_config.compute_gate_on_attention
        and issubclass(runner_cls, AFDRoutedExpertsMoERunner)
    ):
        raise ValueError(
            "model_computes_router_logits requires compute_gate_on_attention "
            "and a connector whose Attention runner routes (DeepEP M2N)",
        )
    parallel_config = vllm_config.parallel_config
    if parallel_config.enable_eplb:
        raise RuntimeError(
            "Remote MoE does not support Attention-local EPLB (enable_eplb)",
        )
    if parallel_config.eplb_config.num_redundant_experts != 0:
        raise RuntimeError(
            "Remote MoE does not support Attention-local redundant experts",
        )
    if vllm_config.aux_output_config.enable_return_routed_experts:
        raise RuntimeError(
            "Remote MoE does not support Attention-local routed_experts capture",
        )
    if "routed_scaling_factor" in moe_kwargs and not math.isfinite(
        moe_kwargs["routed_scaling_factor"],
    ):
        raise ValueError("routed_scaling_factor must be finite")
    # A parameter-free container: no local quantized weights, transforms or
    # EPLB, and unit TP/DP/PCP sizes, so no expert sharding. The P2P runner
    # returns the FFN output, which the FFN role has already scaled.
    factory_kwargs: dict[str, Any] = {
        "gate": gate,
        "quant_config": None,
        "shared_experts": shared_experts,
        "shared_expert_gate": None,
        "routed_input_transform": None,
        "routed_output_transform": None,
        "n_shared_experts": None,
        "fuse_shared_experts": False,
        "routed_scale_mode": routed_scale_mode,
        "enable_eplb": False,
        "num_redundant_experts": 0,
        "is_sequence_parallel": False,
        "tp_size": 1,
        "dp_size": 1,
        "pcp_size": 1,
        "runner_cls": runner_cls,
        "runner_args": None,
        "routed_experts_cls": AFDRemoteRoutedExperts,
        "routed_experts_args": None,
    }
    reserved = moe_kwargs.keys() & factory_kwargs.keys()
    if reserved:
        raise ValueError(
            "Attention remote MoE factory reserves these arguments: "
            + ", ".join(sorted(reserved)),
        )
    if device_type == "npu":
        from afd_plugin.model_executor.ffn.npu.remote import cam_factory_kwargs

        factory_kwargs.update(cam_factory_kwargs())
    return fused_moe.FusedMoEFactory(**moe_kwargs, **factory_kwargs)


__all__ = [
    "BUILD_EXPERT_FIXED_ARGS",
    "AFDRemoteMoEMethod",
    "AFDRemoteMoERunner",
    "AFDRemoteRoutedExperts",
    "AFDRoutedExpertsMoERunner",
    "RemoteFFNProxy",
    "TokenSplitMoEParallelConfig",
    "build_expert",
    "use_remote_experts_factory",
]
