# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
"""Selectable FFN compute backends behind the Async CAM model runner.

The runner owns model loading, connector startup and graph capture; which
FFN implementation computes routed experts is a separate, explicit choice
(``ffn_compute_backend``): the native CAM layered/MC2 executors or the
MegaFFN persistent service graph. Backends share one interface but keep
their own weight contracts: the native executors receive standardized
:class:`QuantizedExpertWeights` (dynamic-quant W4A8/W8A8), the MegaFFN
service receives :class:`ExpertWeightBundle` exports (BF16 or MXFP4_E8M0).
Each converts them with its own kernels, so no backend understands
DeepSeek/DSpark model internals and the runner holds no per-backend
branches.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, cast

import torch
from vllm.logger import init_logger
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered import (
    AsyncCAMLayeredExecutor,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_mega import (
    AsyncCAMMegaExecutor,
)
from afd_plugin.model_executor.ffn.npu.expert_weights import (
    ExpertWeightBundle,
    QuantizedExpertWeights,
    expert_weight_signature,
    validate_expert_weight_bundles,
)
from afd_plugin.validation import cam_receive_capacity

if TYPE_CHECKING:
    from blockrt.models.mega_ffn.ffn_runtime import MegaFfnRunner

    from afd_plugin.config import AFDConfig
    from afd_plugin.connectors.metadata import AFDA2FTransferPayload
    from afd_plugin.connectors.npu.async_cam import (
        AFDAsyncTransferState,
        CAMAsyncAFDConnector,
        MegaFFNServiceBinding,
    )

logger = init_logger(__name__)


class FFNModel(Protocol):
    """Loaded FFN-role model surface consumed by compute backends."""

    def get_experts_layer_indices(self) -> tuple[int, ...]: ...
    def get_expert_weight_bundles(self) -> dict[int, ExpertWeightBundle]: ...
    def get_quantized_expert_weights(
        self,
    ) -> tuple[list[QuantizedExpertWeights], str]: ...


class FFNTransaction(NamedTuple):
    """One routed-expert transaction: output tensor plus received payload.

    ``payload`` is the A2F transfer the native layered executor received and
    answered; graph capture stores both sides. The MegaFFN service graph owns
    dispatch/combine internally, so it reports no payload.
    """

    output: torch.Tensor
    payload: "AFDA2FTransferPayload | None"


class FFNComputeBackend(Protocol):
    """The FFN compute contract the Async CAM runner drives."""

    def build(
        self,
        model: FFNModel,
        draft_model: FFNModel | None,
        connector: CAMAsyncAFDConnector,
        layer_ids: tuple[int, ...],
    ) -> str:
        """Admit loaded weights and construct compute; return the signature.

        Called inside the graph-startup negotiation try, so an exception
        becomes the plan's executor error that every rank fails fast on
        during mode negotiation. An explicit assembly entry (harness or FaaS
        attach) may pre-build; re-entry then only revalidates the layer
        directory and returns the stored signature.
        """
        ...

    def start(self, connector: CAMAsyncAFDConnector) -> None:
        """Bind communication resources after connector initialization."""
        ...

    def execute_step(self, *, single: bool = False) -> torch.Tensor | None:
        """Run the per-step transaction count this implementation owns."""
        ...

    def execute_transaction(
        self,
        *,
        retained_tensors: list[torch.Tensor] | None = None,
        on_payload: Callable[["AFDA2FTransferPayload"], None] | None = None,
        on_output: Callable[[torch.Tensor], None] | None = None,
    ) -> FFNTransaction:
        """Run one A->F->A transaction and return output plus payload.

        During partial graph capture the caller must own resources before the
        matching kernel runs, so a failed capture leaves no dangling device
        buffers: ``on_payload`` fires after Dispatch-Receive returns and
        before compute; ``on_output`` fires after compute and before
        Combine-Send. Both are capture-only and None on eager steps.
        """
        ...

    def stop(self) -> None:
        """Release implementation resources before the connector closes."""
        ...

    @property
    def layer_ids(self) -> tuple[int, ...]: ...

    @property
    def signature(self) -> str | None: ...

    @property
    def needs_eager_fence(self) -> bool:
        """Whether eager steps require a device fence after each step."""
        ...

    @property
    def requires_ordered_shutdown(self) -> bool:
        """Whether stop() must run inside the runner's ordered shutdown."""
        ...

    @property
    def failure(self) -> Exception | None: ...


def merge_expert_weight_bundles(
    model: FFNModel, draft_model: FFNModel | None
) -> dict[int, ExpertWeightBundle]:
    """Merge Target and Draft bundle exports, rejecting gaps and duplicates."""
    merged: dict[int, ExpertWeightBundle] = {}
    for exported_model in (model, draft_model):
        if exported_model is None:
            continue
        exported = exported_model.get_expert_weight_bundles()
        if tuple(sorted(exported)) != tuple(
            sorted(exported_model.get_experts_layer_indices())
        ):
            raise ValueError("Expert bundles do not cover the model MoE layer IDs")
        if merged.keys() & exported.keys():
            raise ValueError(
                "Target and draft expert bundles have duplicate MoE layer IDs"
            )
        merged.update(exported)
    return merged


class MegaFFNServiceBackend:
    """Convert standardized expert bundles into one MegaFFN service graph.

    AFD exports loaded weights as bundles; this backend performs MegaFFN's
    own conversion (the validated ``build_service_weights`` packer), builds
    the persistent service graph on a connector-provided
    :class:`MegaFFNServiceBinding`, and submits epochs to it. It requires the
    eager AFD mode with compute_gate_on_attention: Attention already applied
    routed scaling in its top-k weighting, so the FFN-side pack derives its
    scaling from that premise instead of re-applying the model factor.
    """

    def __init__(
        self,
        afd_config: "AFDConfig",
        device: torch.device,
        requested_mode: Literal["eager", "full"],
    ) -> None:
        self.afd_config = afd_config
        self.device = device
        self.requested_mode = requested_mode
        self._service: "MegaFfnRunner | None" = None
        self._failure: Exception | None = None
        self._signature: str | None = None
        self._layer_ids: tuple[int, ...] = ()

    def build(
        self,
        model: FFNModel,
        draft_model: FFNModel | None,
        connector: "CAMAsyncAFDConnector",
        layer_ids: tuple[int, ...],
    ) -> str:
        from blockrt.models.mega_ffn.ffn_args import MegaFfnArgs
        from blockrt.models.mega_ffn.ffn_runtime import MegaFfnRunner
        from blockrt.models.mega_ffn.weight_loader import build_service_weights

        if self._signature is not None:
            # Built at model load; connector startup only revalidates it.
            service = self._require_service()
            if service.model.config.layer_ids != tuple(layer_ids):
                raise ValueError(
                    "MegaFFN layer directory differs from loaded model layers"
                )
            self._layer_ids = tuple(layer_ids)
            return self._signature
        if model is None or connector.is_initialized:
            raise RuntimeError(
                "Build one MegaFFN service after model load and before CAM startup"
            )
        if self.requested_mode != "eager":
            raise ValueError("MegaFFN service requires eager AFD")
        if connector.ffn_session().requires_drain:
            raise ValueError(
                "MegaFFN service needs a CAM Pull retirement binding before use"
            )
        bundles = validate_expert_weight_bundles(
            merge_expert_weight_bundles(model, draft_model)
        )
        for bundle in bundles.values():
            if (
                bundle.dynamic_eplb
                or bundle.shared_experts
                or bundle.activation != "silu"
                or bundle.swiglu_alpha not in (None, 1)
                or bundle.swiglu_beta not in (None, 0)
                or bundle.activation_situ_beta is not None
                or bundle.activation_situ_linear_beta is not None
            ):
                raise ValueError(
                    "MegaFFN service requires static routed-only SwiGLU experts"
                )
            if bundle.w13.device != self.device:
                raise ValueError(
                    "Loaded experts and MegaFFN worker must share one device"
                )
        limits = {bundle.swiglu_limit for bundle in bundles.values()}
        if len(limits) != 1:
            raise ValueError(
                "MegaFFN Target/Draft layers require one shared swiglu_limit"
            )
        first = bundles[min(bundles)]
        local_experts = first.num_local_experts
        # Bundle validation already proved homogeneity, so any layer's values
        # stand in for the whole set; the canonical (lowest) layer is used.
        binding = connector.prepare_megaffn_service(
            layer_ids=tuple(bundles), local_experts=local_experts, device=self.device
        )
        if binding.device != self.device:
            raise ValueError(
                "MegaFFN service windows and worker must share one device"
            )
        config = binding.config
        if tuple(config.layer_ids) != tuple(bundles):
            raise ValueError(
                "MegaFFN layer directory differs from loaded model layers"
            )
        if config.local_experts != local_experts:
            raise ValueError(
                "MegaFFN service binding expert count differs from loaded experts"
            )
        config = replace(config, swiglu_limit=limits.pop())
        f_side_scaling = self._ffn_side_scaling(first)
        # Two explicit argument sets: packing needs the per-layer expert count
        # while the service runner addresses the pooled global groups. The old
        # flow mutated one shared args object between the two meanings.
        pack_args = MegaFfnArgs(
            hidden_size=first.hidden_size,
            moe_intermediate_size=first.intermediate_size,
            n_routed_experts=local_experts,
            num_experts_per_tok=binding.num_topk,
            routed_scaling_factor=f_side_scaling,
        )
        matrices = {
            layer: (bundle.w13, bundle.w2) for layer, bundle in bundles.items()
        }
        scale_map = {
            layer: (bundle.w13_scale, bundle.w2_scale)
            for layer, bundle in bundles.items()
            if bundle.w13_scale is not None
        }
        weights = (
            build_service_weights(
                pack_args, matrices, rank_idx=binding.recv_rank, scales=scale_map
            )
            if scale_map
            else build_service_weights(pack_args, matrices, rank_idx=binding.recv_rank)
        )
        service_args = MegaFfnArgs(
            hidden_size=first.hidden_size,
            moe_intermediate_size=first.intermediate_size,
            n_routed_experts=config.groups,
            num_experts_per_tok=binding.num_topk,
            routed_scaling_factor=f_side_scaling,
        )
        service = MegaFfnRunner(service_args, device_id=self.device.index)
        # Retain the runner before build: a failed build keeps its resources
        # for shutdown diagnostics instead of leaking them silently.
        self._service = service
        try:
            service.build_graph(
                mode="service",
                persistent=True,
                owner=binding.owner,
                weights=weights,
                config=config,
                group_name=binding.group_name,
            )
        except Exception as exc:
            self._failure = exc
            raise
        self._layer_ids = tuple(layer_ids)
        self._signature = (
            f"megaffn_service:{self._layer_ids}:{weights.hidden}:"
            f"{weights.intermediate}:{service_args.n_routed_experts}"
        )
        return self._signature

    def start(self, connector: "CAMAsyncAFDConnector") -> None:
        self._require_service().start_persistent()

    def execute_step(self, *, single: bool = False) -> torch.Tensor | None:
        # One submission drives a whole epoch across every layer; the
        # persistent service graph owns per-layer scheduling.
        return self.execute_transaction().output

    def execute_transaction(
        self,
        *,
        retained_tensors: list[torch.Tensor] | None = None,
        on_payload: Callable[["AFDA2FTransferPayload"], None] | None = None,
        on_output: Callable[[torch.Tensor], None] | None = None,
    ) -> FFNTransaction:
        del retained_tensors, on_payload, on_output  # Service epochs are
        # replayed, never captured, and own dispatch/combine internally.
        try:
            return FFNTransaction(self._require_service().submit_service(), None)
        except Exception as exc:
            self._failure = exc
            raise

    def stop(self) -> None:
        if self._service is not None:
            self._service.stop_persistent()

    def _require_service(self) -> "MegaFfnRunner":
        if self._service is None:
            raise RuntimeError("MegaFFN service was not built")
        return self._service

    def _ffn_side_scaling(self, bundle: ExpertWeightBundle) -> float:
        """Derive the FFN-side routing scale from the gate placement premise.

        AFDConfig requires compute_gate_on_attention for MegaFFN, so Attention
        already weighted its top-k with the model's routed scaling; scaling
        again on the FFN side would square the factor. The bundle still
        carries the true model factor for diagnostics and for any future
        gate-on-FFN configuration.
        """
        if self.afd_config.compute_gate_on_attention:
            return 1.0
        return bundle.routed_scaling_factor

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return self._layer_ids

    @property
    def signature(self) -> str | None:
        return self._signature

    @property
    def needs_eager_fence(self) -> bool:
        # The persistent service synchronizes its own epochs.
        return False

    @property
    def requires_ordered_shutdown(self) -> bool:
        return self._service is not None

    @property
    def failure(self) -> Exception | None:
        return self._failure

    @property
    def service(self) -> "MegaFfnRunner | None":
        """The live MegaFFN runner, for lifecycle diagnostics and harnesses."""
        return self._service

    @property
    def service_weights(self):
        """The packed ServiceWeightBank, or None before a successful build."""
        return self._service.model.weights if self._service is not None else None

    def service_lifecycle(self) -> dict:
        return dict(self._require_service().service_lifecycle())


class NativeCAMComputeBackend:
    """The existing CAM layered/MC2 executors, unchanged, behind one door.

    Admission errors stay deferred to the graph handshake (they become the
    plan's executor error) so every rank, including Attention, fails fast
    instead of timing out in rendezvous.
    """

    def __init__(
        self,
        afd_config: "AFDConfig",
        device: torch.device,
        requested_mode: Literal["eager", "full"],
    ) -> None:
        del afd_config, requested_mode  # Native compute admits by device alone.
        self.device = device
        self._layered_executor: AsyncCAMLayeredExecutor | None = None
        self._mega_executor: AsyncCAMMegaExecutor | None = None
        self._signature: str | None = None
        self._layer_ids: tuple[int, ...] = ()
        self._connector: "CAMAsyncAFDConnector | None" = None

    def build(
        self,
        model: FFNModel,
        draft_model: FFNModel | None,
        connector: "CAMAsyncAFDConnector",
        layer_ids: tuple[int, ...],
    ) -> str:
        if self._signature is not None:
            return self._signature
        assert model is not None
        if get_ascend_device_type() != AscendDeviceType.A3:
            raise ValueError("layered GMM requires Ascend 910C/A3")
        layers, reason = model.get_quantized_expert_weights()
        if not layers:
            raise ValueError(f"layered GMM target weights are unsupported: {reason}")
        if draft_model is not None:
            draft_layers, reason = draft_model.get_quantized_expert_weights()
            if not draft_layers:
                raise ValueError(
                    f"layered GMM draft weights are unsupported: {reason}"
                )
            layers = [*layers, *draft_layers]
        if tuple(sorted(layer.layer_idx for layer in layers)) != tuple(layer_ids):
            raise ValueError(
                "layered GMM weights do not cover the remote MoE layer IDs"
            )
        self._connector = connector
        self._layer_ids = tuple(layer_ids)
        capacity = cam_receive_capacity()
        if connector.extra_info.ffn_mega_moe:
            self._mega_executor = AsyncCAMMegaExecutor(
                layers,
                topology=connector.topology,
                max_num_batched_tokens=connector.max_num_batched_tokens,
                topk=connector.topk,
                tp_size=connector.tp_size,
                capacity=capacity,
            )
            self._signature = "native_mc2:" + expert_weight_signature(layers, capacity)
            return self._signature
        self._layered_executor = AsyncCAMLayeredExecutor(layers)
        logger.info(
            "Async CAM layered GMM quant=%s layers=%d mode=%s layer_mapping=%s "
            "swiglu_limit=%s ignored=%s",
            layers[0].quantization,
            len(layers),
            "per-channel" if layers[0].per_channel else "per-group",
            self._layered_executor.layer_id_to_slot is not None,
            layers[0].swiglu_limit,
            layers[0].quantization == "W8A8" and bool(layers[0].swiglu_limit),
        )
        self._signature = expert_weight_signature(layers, capacity)
        return self._signature

    def start(self, connector: "CAMAsyncAFDConnector") -> None:
        if self._mega_executor is not None:
            assert connector.comm_args is not None
            self._mega_executor.bind_communication(
                connector.comm_args, connector.group_name
            )

    def execute_step(self, *, single: bool = False) -> torch.Tensor | None:
        rank_ffn_output: torch.Tensor | None = None
        for _ in self._layer_ids[:1] if single else self._layer_ids:
            rank_ffn_output = self.execute_transaction().output
        return rank_ffn_output

    def execute_transaction(
        self,
        *,
        retained_tensors: list[torch.Tensor] | None = None,
        on_payload: Callable[["AFDA2FTransferPayload"], None] | None = None,
        on_output: Callable[[torch.Tensor], None] | None = None,
    ) -> FFNTransaction:
        if self._mega_executor is not None:
            return FFNTransaction(self._mega_executor(), None)
        if self._layered_executor is None or self._connector is None:
            raise RuntimeError("FFN compute backend was not built")
        payload = self._connector.recv_attn_output()
        if on_payload is not None:
            # A partial capture may already reference the received buffers.
            on_payload(payload)
        states = cast("AFDAsyncTransferState", payload.context.states)
        assert states.token_nums_rankid_layeridx is not None
        assert states.group_list is not None
        assert states.dynamic_scales is not None
        output = self._layered_executor(
            payload.hidden_states,
            states.dynamic_scales,
            states.group_list,
            states.token_nums_rankid_layeridx,
            retained_tensors=retained_tensors,
        )
        if on_output is not None:
            # The capture pool must own the result before Combine-Send runs.
            on_output(output)
        self._connector.send_ffn_output(output, payload.context)
        return FFNTransaction(output, payload)

    def stop(self) -> None:
        # Executors release with the backend; the connector close follows.
        self._layered_executor = None
        self._mega_executor = None

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return self._layer_ids

    @property
    def signature(self) -> str | None:
        return self._signature

    @property
    def needs_eager_fence(self) -> bool:
        return True

    @property
    def requires_ordered_shutdown(self) -> bool:
        return False

    @property
    def failure(self) -> Exception | None:
        return None


def create_ffn_compute_backend(
    afd_config: "AFDConfig",
    device: torch.device,
    requested_mode: Literal["eager", "full"],
) -> FFNComputeBackend:
    """Create the configured FFN compute backend; nothing is admitted yet."""
    backend = afd_config.ffn_compute_backend
    if backend == "mega_ffn":
        return MegaFFNServiceBackend(afd_config, device, requested_mode)
    if backend == "native":
        return NativeCAMComputeBackend(afd_config, device, requested_mode)
    raise ValueError(
        f"unknown ffn_compute_backend {backend!r}; expected 'native' or 'mega_ffn'"
    )
