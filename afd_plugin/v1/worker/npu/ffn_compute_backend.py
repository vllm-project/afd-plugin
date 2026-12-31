# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Selectable FFN compute backends behind the Async CAM model runner.

The runner owns model loading, connector startup and graph capture; which
FFN implementation computes routed experts is a separate, explicit choice
(``ffn_compute_backend``): FULL_AFD's native executors (layered GMM and MC2
on A3, registered-buffer expert and MXFP4 on Ascend 950) or the MegaFFN
persistent service graph. Backends share one interface but keep their own
weight contracts: the native quantization paths receive standardized
:class:`QuantizedExpertWeights` (dynamic-quant W4A8/W8A8), the 950 MXFP4
path reads the model's native MoE layers, and the MegaFFN service receives
:class:`ExpertWeightBundle` exports (BF16 or MXFP4_E8M0). Each converts
them with its own kernels, so no backend understands DeepSeek/DSpark model
internals and the runner holds no per-backend branches.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, cast

import torch
from vllm.logger import init_logger

from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered import (
    AsyncCAMLayeredExecutor,
)
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_mega import (
    AsyncCAMMegaExecutor,
)
from afd_plugin.connectors.npu.async_cam_runtime.io_log import cam_logger
from afd_plugin.model_executor.ffn.npu.afd_async_experts import (
    AfdAsyncExpertExecutor,
)
from afd_plugin.model_executor.ffn.npu.afd_async_mxfp import (
    AfdAsyncMXFPExecutor,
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
    )
    from afd_plugin.connectors.npu.async_cam_runtime.backend import (
        RegisteredFFNWork,
    )
    from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_pd_session import (
        CamV2A5PDSession,
    )

logger = init_logger(__name__)


class FFNModel(Protocol):
    """Loaded FFN-role model surface consumed by compute backends."""

    def get_experts_layer_indices(self) -> tuple[int, ...]: ...
    def get_ffn_layer_id_limit(self) -> int: ...
    def get_expert_weight_bundles(self) -> dict[int, ExpertWeightBundle]: ...
    def release_expert_weight_layers(self, layers: tuple[int, ...]) -> None:
        """Withdraw loaded routed tensors after an irreversible host copy."""
        ...

    def get_mxfp_expert_layers(self) -> dict[int, Any]: ...
    def get_quantized_expert_weights(
        self,
    ) -> tuple[list[QuantizedExpertWeights], str]: ...


class FFNTransaction(NamedTuple):
    """One routed-expert transaction: output tensor plus received payload.

    ``payload`` is the A2F transfer the native layered executor received and
    answered; graph capture stores both sides. The MegaFFN service graph and
    the registered-buffer executors own dispatch/combine internally, so they
    report no payload. ``output`` is None when a registered-buffer poll found
    no ready work, or the service stopped. ``service_stopped`` distinguishes
    terminal control results from an empty poll.
    """

    output: torch.Tensor | None
    payload: AFDA2FTransferPayload | None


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
        on_payload: Callable[[AFDA2FTransferPayload], None] | None = None,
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

    def request_service_stop(self) -> None:
        """Request service admission stop without waiting for Device exit."""
        ...

    @property
    def service_stopped(self) -> bool:
        """Whether an epoch returned a terminal service control result."""
        ...

    def stop(self) -> None:
        """Release implementation resources before the connector closes."""
        ...

    @property
    def layer_ids(self) -> tuple[int, ...]: ...

    @property
    def signature(self) -> str | None: ...

    @property
    def requires_service_start(self) -> bool:
        """Wait for every Persistent service before Attention may submit."""
        ...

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

    @property
    def startup_failed(self) -> bool:
        """Whether startup failed before a receiver could begin submitting."""
        ...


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


def _upload_persistent_bank(bank_type, keys, geometry, host, device):
    return bank_type(tuple(keys), *geometry, *(t.to(device) for t in host))


def _pack_persistent_layers(bundles, pack, args, rank, *, stride=None, host=False):
    """Pack before padding so the loader preserves the MXFP4 NZ scale layout."""
    total = (
        stride * len(bundles)
        if stride
        else sum(b.num_local_experts for b in bundles.values())
    )
    keys = []
    offset = 0
    bank: list[torch.Tensor] = []
    for layer, b in bundles.items():
        matrices = {layer: (b.w13, b.w2)}
        if b.w13_scale is None:
            part = pack(args, matrices, rank_idx=rank)
        else:
            part = pack(
                args,
                matrices,
                rank_idx=rank,
                scales={layer: (b.w13_scale, b.w2_scale)},
            )
        if not bank:
            bank_type = type(part)
            geometry = part.hidden, part.intermediate
            bank = [
                t.new_empty((total, *t.shape[1:]), device="cpu" if host else t.device)
                for t in part[3:]
            ]
        if stride:
            # V2 DR addresses layer * target_stride + local_id without V1 offsets.
            keys.extend((layer, rank * stride + i) for i in range(stride))
        else:
            keys.extend(part.group_keys)
        end = offset + b.num_local_experts
        next_offset = offset + (stride or b.num_local_experts)
        for dst, src in zip(bank, part[3:], strict=True):
            dst[offset:end].copy_(src)
            if end < next_offset:
                dst[end:next_offset].zero_()
        offset = next_offset
        del part, src
    return bank_type(tuple(keys), *geometry, *bank)


def _stage_persistent_bank(
    model, bundles, pack, args, rank, device, *, draft_model=None, stride=None
):
    """Transfer exclusive ownership from the loaded FFN to the packed bank.

    Raw and packed MXFP4 banks can exceed available device memory together.
    Serialize host staging across local workers sharing the same temp directory.
    No distributed barrier is needed. A failed transfer aborts worker startup.
    """
    # Worker-only dependency. Keep CPU-only imports portable.
    import fcntl

    with (Path(tempfile.gettempdir()) / "afd-megaffn-pack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bank = _pack_persistent_layers(
            bundles, pack, args, rank, stride=stride, host=True
        )
        keys, hidden, intermediate, *host = bank
        # All blocking D2H copies completed. Each loader owns only its layers.
        if draft_model is None:
            model.release_expert_weight_layers(tuple(bundles))
        else:
            for owner in (model, draft_model):
                owner.release_expert_weight_layers(owner.get_experts_layer_indices())
        bundles.clear()
        if device.type == "npu":
            torch.npu.empty_cache()
        host_bytes = sum(t.nbytes for t in host)
        free_before = (
            int(torch.npu.mem_get_info(device)[0]) if device.type == "npu" else None
        )
        logger.info(
            "MegaFFN staged %d groups on host host_bytes=%d device_free_before=%s",
            len(keys),
            host_bytes,
            free_before,
        )
        weights = _upload_persistent_bank(
            type(bank), keys, (hidden, intermediate), host, device
        )
        if device.type == "npu" and free_before is not None:
            free_after = int(torch.npu.mem_get_info(device)[0])
            logger.info(
                "MegaFFN bank uploaded device_free_before=%d "
                "device_free_after=%d device_delta=%d",
                free_before,
                free_after,
                free_before - free_after,
            )
        return weights


def _validate_linear_shard(
    connector: CAMAsyncAFDConnector,
    layer: int,
    expert_map: torch.Tensor | None,
    count: int,
) -> None:
    """The compact weight order must match Attention's rank-strided CAM IDs."""
    rank = connector.topology.role_rank
    expected = [-1] * (connector.ffn_size * count)
    expected[rank * count : (rank + 1) * count] = range(count)
    if expert_map is None or expert_map.tolist() != expected:
        raise ValueError(f"F{rank} layer {layer} expert map mismatch")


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
        afd_config: AFDConfig,
        device: torch.device,
        requested_mode: Literal["eager", "full"],
    ) -> None:
        self.afd_config = afd_config
        self.device = device
        self.requested_mode = requested_mode
        self._service: MegaFfnRunner | None = None
        self._persistent_pd = False
        self._failure: Exception | None = None
        self._signature: str | None = None
        self._layer_ids: tuple[int, ...] = ()
        self._weights = None
        self._started = False
        self._startup_failed = False
        self._service_stopped = False
        self._connector: CAMAsyncAFDConnector | None = None

    def build(
        self,
        model: FFNModel,
        draft_model: FFNModel | None,
        connector: CAMAsyncAFDConnector,
        layer_ids: tuple[int, ...],
    ) -> str:
        from blockrt.models.mega_ffn.ffn_args import MegaFfnArgs
        from blockrt.models.mega_ffn.ffn_runtime import MegaFfnRunner
        from blockrt.models.mega_ffn.weight_loader import build_service_weights

        if self._signature is not None:
            # Built at model load; connector startup only revalidates it.
            if self._layer_ids != tuple(layer_ids):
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
        session = connector.ffn_session()
        self._persistent_pd = getattr(session, "persistent_pd", False)
        if session.requires_drain and not self._persistent_pd:
            raise ValueError(
                "MegaFFN service needs a CAM Pull retirement binding before use"
            )
        if self._persistent_pd:
            if tuple(layer_ids) != tuple(range(len(layer_ids))):
                raise ValueError(
                    "CAM V2 Persistent requires dense target and draft layer IDs"
                )
            from blockrt.models.mega_ffn.cam_v2 import load_network_provider

            # persistent_pd is negotiated only by the CAM V2 PD session, which
            # owns the source slots the provider is loaded against.
            pd_session = cast("CamV2A5PDSession", session)
            load_network_provider(
                pd_session.source_slots,
                pd_session.topology.ffn_size,
                pd_session.hidden,
                pd_session.topology.expert_per_rank,
            )
        logger.info(
            "MegaFFN bundle export begin device=%s layers=%s", self.device, layer_ids
        )
        draft_layout = (
            connector.linear_draft_layout()
            if draft_model is not None
            and (connector.ffn_size > 1 or self._persistent_pd)
            else None
        )
        bundles = validate_expert_weight_bundles(
            merge_expert_weight_bundles(model, draft_model),
            allow_variable_expert_count=draft_model is not None
            and (connector.ffn_size == 1 or draft_layout is not None),
        )
        if draft_layout is not None and draft_model is not None:
            first_draft, draft_count, _ = draft_layout
            rank = connector.topology.role_rank
            target_layers = model.get_mxfp_expert_layers()
            draft_layers = draft_model.get_mxfp_expert_layers()
            if tuple(bundles) != tuple(layer_ids):
                raise ValueError(
                    "MegaFFN expert shards differ from CAM layer directory"
                )
            for layer, bundle in bundles.items():
                count = (
                    draft_count if layer >= first_draft else connector.expert_per_rank
                )
                if bundle.num_local_experts != count:
                    raise ValueError(
                        f"MegaFFN F{rank} layer {layer} expected {count} experts, "
                        f"got {bundle.num_local_experts}"
                    )
                # Verify the loader's actual global-to-local map before giving
                # the compact bank a linear directory derived from CAM rank.
                if connector.ffn_size > 1:
                    layers = draft_layers if layer >= first_draft else target_layers
                    expert_map = layers[layer].experts.routed_experts.expert_map
                    _validate_linear_shard(connector, layer, expert_map, count)
                logger.info(
                    "MegaFFN F%d layer=%d linear shard=[%d,%d) count=%d",
                    rank,
                    layer,
                    rank * count,
                    (rank + 1) * count,
                    count,
                )
        logger.info("MegaFFN bundle export complete layers=%s", tuple(bundles))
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
        if not connector.ffn_session().supports_megaffn_service:
            raise NotImplementedError(
                "CAM MegaFFN service communication binding is not available"
            )
        first = bundles[min(bundles)]
        local_experts = first.num_local_experts
        hidden_size = first.hidden_size
        intermediate_size = first.intermediate_size
        quant_format = first.quant_format
        total_experts = sum(bundle.num_local_experts for bundle in bundles.values())
        if any(bundle.num_local_experts > local_experts for bundle in bundles.values()):
            raise ValueError("Expert bundle exceeds CAM session expert capacity")
        self._swiglu_limit = limits.pop()
        f_side_scaling = self._ffn_side_scaling(first)
        # Two explicit argument sets: packing needs the per-layer expert count
        # while the service runner addresses the pooled global groups. The old
        # flow mutated one shared args object between the two meanings.
        pack_args = MegaFfnArgs(
            hidden_size=hidden_size,
            moe_intermediate_size=intermediate_size,
            n_routed_experts=local_experts,
            num_experts_per_tok=connector.topk,
            routed_scaling_factor=f_side_scaling,
        )
        logger.info(
            "MegaFFN weight conversion and WeightBank begin "
            "format=%s layers=%s experts=%d device=%s",
            quant_format,
            tuple(bundles),
            local_experts,
            self.device,
        )
        # Staging clears the bundle dictionary before upload. Drop the last
        # loop and metadata references so no raw routed Tensor survives there.
        del first, bundle
        stride = None
        if self._persistent_pd and total_experts != local_experts * len(bundles):
            stride = local_experts
            total_experts = local_experts * len(bundles)
        if (
            self._persistent_pd
            and quant_format == "MXFP4_E8M0"
            and self.device.type == "npu"
            and sum(
                cast(torch.Tensor, t).nbytes // b.num_local_experts * local_experts
                for b in bundles.values()
                for t in (b.w13, b.w2, b.w13_scale, b.w2_scale)
            )
            > torch.npu.mem_get_info(self.device)[0]
        ):
            weights = _stage_persistent_bank(
                model,
                bundles,
                build_service_weights,
                pack_args,
                connector.topology.role_rank,
                self.device,
                draft_model=draft_model,
                stride=stride,
            )
        elif stride is not None:
            weights = _pack_persistent_layers(
                bundles,
                build_service_weights,
                pack_args,
                connector.topology.role_rank,
                stride=stride,
            )
        else:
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
                    pack_args,
                    matrices,
                    rank_idx=connector.topology.role_rank,
                    scales=scale_map,
                )
                if scale_map
                else build_service_weights(
                    pack_args, matrices, rank_idx=connector.topology.role_rank
                )
            )
        logger.info(
            "MegaFFN WeightBank ready groups=%d device=%s",
            total_experts,
            self.device,
        )
        service_args = MegaFfnArgs(
            hidden_size=hidden_size,
            moe_intermediate_size=intermediate_size,
            n_routed_experts=total_experts,
            num_experts_per_tok=connector.topk,
            routed_scaling_factor=f_side_scaling,
        )
        self._service = MegaFfnRunner(service_args, device_id=self.device.index)
        self._weights = weights
        self._local_experts = local_experts
        # Managed CAM uses budget scheduling. Its model-wide layer domain must
        # include configured draft IDs, independently of local registration.
        # This is not a Target/Draft SLO progress estimate.
        self._model_total_layers = (
            connector.vllm_config.model_config.hf_config.num_hidden_layers
        )
        if draft_model is not None:
            draft_limit = draft_model.get_ffn_layer_id_limit()
            if type(draft_limit) is not int or draft_limit <= 0:
                raise ValueError("Draft FFN layer domain must be a positive integer")
            self._model_total_layers = max(self._model_total_layers, draft_limit)
        self._layer_ids = tuple(layer_ids)
        self._signature = (
            f"megaffn_service:{self._layer_ids}:{weights.hidden}:"
            f"{weights.intermediate}:{service_args.n_routed_experts}"
        )
        logger.info("MegaFFN WeightBank ready signature=%s", self._signature)
        return self._signature

    @property
    def requires_service_start(self) -> bool:
        return self._persistent_pd

    def start(self, connector: CAMAsyncAFDConnector) -> None:
        if self._failure is not None:
            raise RuntimeError(
                "MegaFFN startup failed; retain resources"
            ) from self._failure
        if self._started:
            return
        service = self._require_service()
        try:
            binding = connector.prepare_megaffn_service(
                layer_ids=self._layer_ids,
                local_experts=self._local_experts,
                device=self.device,
            )
            self._connector = connector
            if binding.device != self.device:
                raise ValueError("MegaFFN binding differs from loaded weight device")
            service.build_graph(
                mode="service",
                persistent=True,
                owner=binding.owner,
                weights=self._weights,
                model_config={
                    "layer_ids": self._layer_ids,
                    "model_total_layers": self._model_total_layers,
                    "local_experts": self._local_experts,
                    "swiglu_limit": self._swiglu_limit,
                },
                group_name=binding.group_name,
                **({"aic_num": binding.aic_num} if binding.aic_num is not None else {}),
            )
        except Exception as exc:
            # No daemon was launched; the connector can reclaim its allocation.
            self._failure = exc
            self._startup_failed = True
            if self._connector is not None:
                try:
                    connector.release_megaffn_service()
                    self._connector = None
                except Exception as release_error:
                    exc.add_note(
                        f"MegaFFN lease release also failed: {release_error!r}"
                    )
            raise
        # Launch can fail after Device work begins. Treat the attempt as live
        # until Runtime verifies final Stop, including readiness-barrier failure.
        self._started = True
        try:
            service.start_persistent()
            self._service_stopped = False
            if self._persistent_pd:
                connector.graph_startup.service_ready()
                connector.graph_startup.wait_service_ready(
                    timeout_seconds=connector.extra_info.registration_timeout_s
                )
            else:
                connector.graph_startup.phase("megaffn-ready", timeout_seconds=900)
        except Exception as exc:
            # A failed launch may have reached Device. Keep the allocation leased.
            self._failure = exc
            self._startup_failed = True
            raise
        logger.info("MegaFFN Persistent ready device=%s", self.device)

    def execute_step(self, *, single: bool = False) -> torch.Tensor | None:
        # One submission drives one finite service epoch. Device metadata
        # selects its layer and experts from the shared WeightBank.
        return self.execute_transaction().output

    def execute_transaction(
        self,
        *,
        retained_tensors: list[torch.Tensor] | None = None,
        on_payload: Callable[[AFDA2FTransferPayload], None] | None = None,
        on_output: Callable[[torch.Tensor], None] | None = None,
    ) -> FFNTransaction:
        del retained_tensors, on_payload, on_output  # Service epochs are
        # replayed, never captured, and own dispatch/combine internally.
        try:
            from blockrt.models.mega_ffn.cam_service import ServiceStopResult

            result = self._require_service().submit_service()
            if isinstance(result, ServiceStopResult):
                if result.outcome not in ("stopped_empty", "stopped_drained"):
                    raise RuntimeError(
                        f"Unknown MegaFFN stop outcome: {result.outcome}"
                    )
                self._service_stopped = True
                return FFNTransaction(None, None)
            return FFNTransaction(result, None)
        except Exception as exc:
            self._failure = exc
            raise

    def request_service_stop(self) -> None:
        # The documented Stop request is safe to publish during an in-flight
        # Submit: the runtime rejects only traffic that arrives afterwards.
        # PD callers therefore wait for source quiet on their side (see the
        # model runner shutdown path) before publishing, so tail traffic A
        # still dispatches is never rejected.
        if (
            self._started
            and not self._require_service().service_lifecycle()["stop_verified"]
        ):
            # Runtime retains its Runner/Owner if publication fails. Propagate
            # the original error; only final verified Stop releases the lease.
            self._require_service().request_service_stop()

    @property
    def service_stopped(self) -> bool:
        return self._service_stopped

    def stop(self) -> None:
        if self._failure is not None and not self._startup_failed:
            raise RuntimeError("MegaFFN failed; retain resources") from self._failure
        if self._started:
            service = self._require_service()
            service.stop_persistent()
            if not service.service_lifecycle()["stop_verified"]:
                raise RuntimeError("MegaFFN stop is unverified; retain resources")
            assert self._connector is not None
            if self._persistent_pd:
                # Native close requires zero outstanding tensor views.
                service.release_pd_graph()
            self._connector.release_megaffn_service()
            self._connector = None
            self._started = False
        elif self._connector is not None:
            # Retry a failed pre-launch lease release; no Device was launched.
            self._connector.release_megaffn_service()
            self._connector = None

    def _require_service(self) -> MegaFfnRunner:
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
    def startup_failed(self) -> bool:
        return self._startup_failed

    @property
    def failure(self) -> Exception | None:
        return self._failure

    @property
    def service(self) -> MegaFfnRunner | None:
        """The live MegaFFN runner, for lifecycle diagnostics and harnesses."""
        return self._service

    @property
    def service_weights(self):
        """The packed ServiceWeightBank, or None before a successful build."""
        return self._weights

    def service_lifecycle(self) -> dict:
        return dict(self._require_service().service_lifecycle())


class CamV2ComputeBackend:
    """FULL_AFD's native executors behind one door.

    The backend owns the executor selection that used to live in the runner:
    on Ascend 950/A5 the AFD_ASYNC registered-buffer session drives either
    the MXFP4 executor (``dynamic_quant == 0``) or the dynamic-quant expert
    executor; on A3 the layered GMM executor serves the push path and the
    MC2 executor serves ``ffn_mega_moe``. Selection happens once in
    ``build()``; execution dispatches on which executor was constructed, so
    no session lookups run in the hot path.

    Admission errors stay deferred to the graph handshake (they become the
    plan's executor error) so every rank, including Attention, fails fast
    instead of timing out in rendezvous.
    """

    _fixed_capacity_ffn = False

    def __init__(
        self,
        afd_config: AFDConfig,
        device: torch.device,
        requested_mode: Literal["eager", "full"],
    ) -> None:
        del afd_config, requested_mode  # Native compute admits by connector alone.
        self.device = device
        self._layered_executor: AsyncCAMLayeredExecutor | None = None
        self._afd_async_executor: (
            AfdAsyncExpertExecutor | AfdAsyncMXFPExecutor | None
        ) = None
        self._draft_executor: AfdAsyncMXFPExecutor | None = None
        self._mega_executor: AsyncCAMMegaExecutor | None = None
        # The registered-buffer session hands out one work object; holding it
        # is what lets execute_transaction() poll batches later. Without it a
        # constructed executor would silently return no work forever.
        self._registered_work: RegisteredFFNWork | None = None
        self._signature: str | None = None
        self._layer_ids: tuple[int, ...] = ()
        self._connector: CAMAsyncAFDConnector | None = None

    def build(
        self,
        model: FFNModel,
        draft_model: FFNModel | None,
        connector: CAMAsyncAFDConnector,
        layer_ids: tuple[int, ...],
    ) -> str:
        if self._signature is not None:
            # Built at model load; connector startup only revalidates it.
            if self._layer_ids != tuple(layer_ids):
                raise ValueError(
                    "Native executor layer directory differs from the startup plan"
                )
            return self._signature
        assert model is not None
        if connector.dynamic_quant == 0:
            return self._build_mxfp_executor(model, draft_model, connector, layer_ids)
        layers, reason = model.get_quantized_expert_weights()
        if not layers:
            raise ValueError(f"layered GMM target weights are unsupported: {reason}")
        if draft_model is not None:
            draft_layers, reason = draft_model.get_quantized_expert_weights()
            if not draft_layers:
                raise ValueError(f"layered GMM draft weights are unsupported: {reason}")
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
        session = connector.ffn_session()
        if session.registered_work is not None:
            self._registered_work = session.registered_work
            self._afd_async_executor = AfdAsyncExpertExecutor(layers)
            self._signature = "afd_async:" + expert_weight_signature(layers, capacity)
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

    def _build_mxfp_executor(
        self,
        model: FFNModel,
        draft_model: FFNModel | None,
        connector: CAMAsyncAFDConnector,
        layer_ids: tuple[int, ...],
    ) -> str:
        """Ascend 950 native MXFP4 path over the AFD_ASYNC registered session."""
        from afd_plugin.compat.npu.afd_async_mxfp_stack import (
            load_afd_async_ffn_extension,
        )
        from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_pd_session import (
            CamV2A5PDSession,
        )
        from afd_plugin.model_executor.ffn.npu.afd_async_mxfp import (
            AfdAsyncMXFPExecutor,
        )
        from afd_plugin.model_executor.models.npu.deepseek_v4 import (
            AFDDeepseekV4ForCausalLM,
        )

        session = connector.ffn_session()
        if session.registered_work is None:
            raise ValueError(
                "MXFP4 BF16 Push requires the Ascend 950 AFD_ASYNC session"
            )
        self._fixed_capacity_ffn = isinstance(session, CamV2A5PDSession)
        if not isinstance(model, AFDDeepseekV4ForCausalLM):
            # Keep V4 workers independent of the V4.1 Engram imports.
            from afd_plugin.model_executor.models.npu.deepseek_v41 import (
                AFDDeepseekV41ForCausalLM,
            )

            if not self._fixed_capacity_ffn or not isinstance(
                model, AFDDeepseekV41ForCausalLM
            ):
                raise ValueError("MXFP4 requires a DeepSeek V4 or CAM V2 V4.1 adapter")
        load_afd_async_ffn_extension()
        layers_by_id = model.get_mxfp_expert_layers()
        draft_layers = {}
        if draft_model is not None:
            layout = connector.linear_draft_layout()
            if not self._fixed_capacity_ffn or layout is None:
                raise ValueError("Native MXFP4 draft layers require CAM V2 DSpark")
            first, local_count, _ = layout
            draft_layers = draft_model.get_mxfp_expert_layers()
            if (
                not draft_layers
                or tuple(sorted(layers_by_id)) != tuple(range(first))
                or tuple(sorted(draft_layers))
                != tuple(range(first, draft_model.get_ffn_layer_id_limit()))
            ):
                raise ValueError(
                    "CAM V2 DSpark requires contiguous target and draft layers"
                )
            if connector.ffn_size > 1:
                for layer, moe in layers_by_id.items():
                    _validate_linear_shard(
                        connector,
                        layer,
                        moe.experts.routed_experts.expert_map,
                        connector.expert_per_rank,
                    )
                for layer, moe in draft_layers.items():
                    _validate_linear_shard(
                        connector,
                        layer,
                        moe.experts.routed_experts.expert_map,
                        local_count,
                    )
            # Layered GMM requires a uniform expert dimension per weight bank.
            self._draft_executor = AfdAsyncMXFPExecutor(
                draft_layers, local_count, device_layered=True
            )
        if tuple(sorted(layers_by_id)) + tuple(sorted(draft_layers)) != layer_ids:
            raise ValueError("MXFP4 weights do not cover the negotiated MoE layer IDs")
        self._connector = connector
        self._registered_work = session.registered_work
        self._layer_ids = tuple(layer_ids)
        self._afd_async_executor = AfdAsyncMXFPExecutor(
            layers_by_id,
            connector.expert_per_rank,
            device_layered=self._fixed_capacity_ffn,
        )
        cam_logger.info(
            "AFD_ASYNC W4A8MXFP executor: world_rank=%d layers=%d local_experts=%d",
            connector.world_rank,
            len(layers_by_id),
            connector.expert_per_rank,
        )
        self._signature = self._afd_async_executor.signature
        if self._draft_executor is not None:
            self._signature += ":" + self._draft_executor.signature
        return self._signature

    def start(self, connector: CAMAsyncAFDConnector) -> None:
        if self._mega_executor is not None:
            assert connector.comm_args is not None
            self._mega_executor.bind_communication(
                connector.comm_args, connector.group_name
            )

    def execute_step(self, *, single: bool = False) -> torch.Tensor | None:
        if self._afd_async_executor is not None:
            # AFD_ASYNC selects one transaction slice across layers per poll;
            # looping per layer would double-consume the registered work.
            return self.execute_transaction().output
        rank_ffn_output: torch.Tensor | None = None
        for _ in self._layer_ids[:1] if single else self._layer_ids:
            rank_ffn_output = self.execute_transaction().output
        return rank_ffn_output

    def execute_transaction(
        self,
        *,
        retained_tensors: list[torch.Tensor] | None = None,
        on_payload: Callable[[AFDA2FTransferPayload], None] | None = None,
        on_output: Callable[[torch.Tensor], None] | None = None,
    ) -> FFNTransaction:
        if self._mega_executor is not None:
            return FFNTransaction(self._mega_executor(), None)
        if self._afd_async_executor is not None:
            executor = self._afd_async_executor
            if isinstance(executor, AfdAsyncMXFPExecutor) and executor.device_layered:
                executor.prepare_first_receive()
                if self._draft_executor is not None:
                    self._draft_executor.prepare_first_receive()
            batch = (
                self._registered_work.poll_experts()
                if self._registered_work is not None
                else None
            )
            if batch is None:
                # No ready work: an empty transaction, not an error. The
                # session decides when the next poll may run.
                return FFNTransaction(None, None)
            assert self._connector is not None
            executor = self._afd_async_executor
            if isinstance(executor, AfdAsyncMXFPExecutor) and executor.device_layered:
                from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_session import (  # noqa: E501
                    CamV2Slice,
                )

                state = batch.context.states
                if (
                    not isinstance(state, CamV2Slice)
                    or state.device_layer_index is None
                    or state.device_group_list is None
                ):
                    raise RuntimeError(
                        "The device-selected MXFP slice lost its layer or group list"
                    )
                groups = state.device_group_list
                index = state.device_layer_index
                if (
                    self._draft_executor is not None
                    and batch.context.metadata.layer_idx >= len(executor.layers)
                ):
                    # DR writes target-width counts. Draft routes only occupy
                    # the first local_count groups on each F rank.
                    index = index - len(executor.layers)
                    executor = self._draft_executor
                    groups = groups[: executor.local_experts]
                output = executor.run_device_selected(
                    batch.hidden_states,
                    groups,
                    index,
                    batch.output,
                    dispatch_scale=state.dispatch_scale,
                )
            else:
                assert batch.output is not None
                output = executor(batch.hidden_states, batch.groups, batch.output)
            self._connector.send_ffn_output(output, batch.context)
            return FFNTransaction(output, None)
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

    @property
    def requires_service_start(self) -> bool:
        return False

    def request_service_stop(self) -> None:
        pass

    @property
    def service_stopped(self) -> bool:
        return False

    def stop(self) -> None:
        # Drop executor and work references; the connector/session resources
        # they borrow stay owned (and released) by the connector itself.
        self._layered_executor = None
        self._afd_async_executor = None
        self._draft_executor = None
        self._mega_executor = None
        self._registered_work = None

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return self._layer_ids

    @property
    def signature(self) -> str | None:
        return self._signature

    @property
    def needs_eager_fence(self) -> bool:
        # The fixed-capacity session checks completion on its own stream.
        return not self._fixed_capacity_ffn

    @property
    def requires_ordered_shutdown(self) -> bool:
        return False

    @property
    def startup_failed(self) -> bool:
        return False

    @property
    def failure(self) -> Exception | None:
        return None


def create_ffn_compute_backend(
    afd_config: AFDConfig,
    device: torch.device,
    requested_mode: Literal["eager", "full"],
) -> FFNComputeBackend:
    """Create the configured FFN compute backend; nothing is admitted yet."""
    backend = afd_config.ffn_compute_backend
    if backend == "mega_ffn":
        return MegaFFNServiceBackend(afd_config, device, requested_mode)
    if backend == "native":
        return CamV2ComputeBackend(afd_config, device, requested_mode)
    raise ValueError(
        f"unknown ffn_compute_backend {backend!r}; expected 'native' or 'mega_ffn'"
    )
