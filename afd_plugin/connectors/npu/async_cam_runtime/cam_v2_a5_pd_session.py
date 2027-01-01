# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Role-specific CAM V2 transport sharing one FFN weight bank."""

from __future__ import annotations

import os
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import torch

from afd_plugin._cam_v2_topology import network_layer
from afd_plugin.connectors.metadata import (
    AFDA2FTransferPayload,
    AFDTransferContext,
    AFDTransferMetadata,
)
from afd_plugin.connectors.npu.async_cam_runtime.backend import (
    DispatchLimits,
    RegisteredExpertBatch,
)
from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_session import (
    CAM_V2_SOURCE_ROWS,
    CAM_V2_TIMEOUT_SECONDS,
    EXPERT_ALIGNMENT,
    CamV2A5Session,
    CamV2Slice,
    CamV2Source,
    CamV2SourceMode,
    cam_logger,
)
from afd_plugin.distributed.cam_v2_pd import (
    CAM_V2_MAX_ROLE_SOURCES,
    DA_MAX_WINDOWS,
    DA_WINDOW_TOKENS,
    PA_ROUND_LIMIT,
    CamV2PDRole,
    cam_v2_role_source_masks,
)

if TYPE_CHECKING:
    from afd_plugin._C_ascend import CamV2Owner
    from afd_plugin.connectors.npu.async_cam import AFDAsyncTopology
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
        AsyncCAMGraphStartup,
    )

# Byte offsets asserted by the PA build's afd_native_ffn_active.hpp. Read
# transaction control only after the stream which owns the update completes.
_ACTIVE = 9 * 1024 * 1024
_RETIRED = 3
_NEXT_PIECE = 6
_PA = "pa"
_DA = "da"
# Observation is eight uint64 words for each source in each PA/DA window.
_POLL_TIMESTAMP_WORDS = (1 + DA_MAX_WINDOWS) * CAM_V2_MAX_ROLE_SOURCES * 8
CAM_V2_MAX_LAYERS = 64
_PA_FACTOR = "BATCH_SIZE_FACTOR"
_PROVIDER = "AFD_CAM_V2_OPAPI_LIB_PATH"


def _configure_provider() -> None:
    """Resolve the V2 library before the first lazy ACLNN symbol lookup."""
    explicit = os.environ.get(_PROVIDER)
    if explicit:
        if not Path(explicit).is_file():
            raise RuntimeError(f"Invalid {_PROVIDER}: {explicit}")
        return
    roots = [
        Path(p)
        for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
        if p
    ]
    roots.append(
        Path(__file__).resolve().parents[3]
        / "_cann_ops_custom_v2/vendors/afd-plugin-v2"
    )
    candidates = {
        lib.resolve()
        for root in roots
        if (lib := root / "op_api/lib/libafd_async_opapi_v2.so").is_file()
    }
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one CAM V2 operator library, found {len(candidates)}. "
            f"Set {_PROVIDER} explicitly."
        )
    os.environ[_PROVIDER] = str(candidates.pop())


def _control_view(
    workspace: torch.Tensor, byte_offset: int, size: int, dtype: torch.dtype
) -> torch.Tensor:
    return workspace[byte_offset : byte_offset + size].view(dtype)


def _pa_capacity(dp_tokens: int, topk: int, ffn_ranks: int) -> int:
    """One PA DP per transaction, independent of TP width and other DPs."""
    try:
        value = os.environ.get(_PA_FACTOR, "1.2")
        if not value.isascii() or "_" in value:
            raise ValueError(f"Invalid {_PA_FACTOR}")
        factor = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid {_PA_FACTOR}") from exc
    if not factor.is_finite() or not 1 <= factor <= topk:
        raise ValueError(f"{_PA_FACTOR} must be between 1 and topk ({topk})")
    # Exact decimal arithmetic avoids allocating another block at a boundary.
    mul, div = factor.as_integer_ratio()
    numerator = dp_tokens * topk * mul
    denominator = ffn_ranks * div * EXPERT_ALIGNMENT
    blocks = (numerator + denominator - 1) // denominator
    # One token may touch topk distinct experts. Keep all its routes together.
    return max(topk, blocks) * EXPERT_ALIGNMENT


class CamV2A5PDSession(CamV2A5Session):
    """Run fixed PA and DA owners on the same eager connector stream."""

    signature_prefix = "native_a5_single_batch:pd_v1:"

    def __init__(
        self,
        startup: AsyncCAMGraphStartup,
        topology: AFDAsyncTopology,
        hidden: int,
        topk: int,
        capacity: int,
        tp: int,
        *,
        pd_role: CamV2PDRole,
        dp_width: int | None = None,
        persistent: bool = False,
        da_window_count: int = 1,
        attention_topology: str = "mixed",
        num_pa_dps: int | None = None,
        dispatch_dtype: str = "mxfp8",
        pa_comm_round_tokens: int = PA_ROUND_LIMIT,
        use_graph_cam_ops: bool = False,
    ) -> None:
        if not 1 <= da_window_count <= DA_MAX_WINDOWS:
            raise ValueError(
                f"CAM V2 DA requires between 1 and {DA_MAX_WINDOWS} windows"
            )
        if not 1 <= pa_comm_round_tokens <= PA_ROUND_LIMIT:
            raise ValueError(f"pa_comm_round_tokens must be in [1, {PA_ROUND_LIMIT}]")
        if dispatch_dtype not in ("mxfp8", "bf16"):
            raise ValueError("dispatch_dtype must be mxfp8 or bf16")
        self.dp_width = tp if dp_width is None else dp_width
        pa_mask, da_mask = cam_v2_role_source_masks(
            topology.attn_size, attention_topology, self.dp_width, num_pa_dps
        )
        self.independent_pa = pa_mask.bit_count() > self.dp_width
        self._source_masks = {_PA: pa_mask, _DA: da_mask}
        if pd_role != "shared_ffn" and not self._source_masks[pd_role]:
            raise ValueError(f"CAM V2 PD role {pd_role} is disabled")
        # Equal physical rows across the DP keep all sources on the same
        # generation, even when one PCP rank has no valid decoder rows.
        self.pa_round_tokens = (
            pa_comm_round_tokens + self.dp_width - 1
        ) // self.dp_width
        self.pa_comm_round_tokens = pa_comm_round_tokens
        self.pa_rows = _pa_capacity(pa_comm_round_tokens, topk, topology.ffn_size)
        # A PA piece cannot span DPs. Other DPs and DA sources never
        # increase its maximum, even when the role domains reuse rank IDs.
        maximum = (
            self.dp_width * CAM_V2_SOURCE_ROWS * topk
            + topology.expert_per_rank * (EXPERT_ALIGNMENT - 1)
        )
        maximum = (
            (maximum + EXPERT_ALIGNMENT - 1) // EXPERT_ALIGNMENT * EXPERT_ALIGNMENT
        )
        self.pa_rows = min(self.pa_rows, maximum)
        super().__init__(
            startup,
            topology,
            hidden,
            topk,
            capacity,
            tp,
            self.pa_rows,
            role_sources=max(pa_mask.bit_count(), da_mask.bit_count()),
            use_graph_cam_ops=use_graph_cam_ops,
        )
        # Keep global rank IDs for startup and teardown. Independent role
        # owners may compact the DA sources into their own communication
        # domain. Both domains still address every real FFN partition.
        if topology.attn_size > self.source_slots:
            self._source_masks[_DA] = da_mask >> pa_mask.bit_count()
            if pd_role == _DA:
                self.transport_rank -= pa_mask.bit_count()
        self.pd_role = pd_role
        self.persistent_pd = persistent
        if persistent and (not pa_mask or not da_mask or dispatch_dtype != "bf16"):
            raise ValueError(
                "CAM V2 Persistent requires mixed PA/DA and dispatch_dtype=bf16"
            )
        if (pd_role == "shared_ffn") != (topology.world_rank >= topology.attn_size):
            raise ValueError("CAM V2 PD role and FFN rank disagree")
        self._closing = False
        self.pa_window_count = 1
        self._pa_arenas: tuple[dict[str, torch.Tensor], ...] = ()
        self.da_window_count = da_window_count
        self.dispatch_fp8 = dispatch_dtype == "mxfp8"
        if pd_role == _DA:
            self.capacity = min(self.capacity, DA_WINDOW_TOKENS)
        self._pa_span = (
            CAM_V2_SOURCE_ROWS + self.pa_round_tokens - 1
        ) // self.pa_round_tokens
        self._bind_source_limits()
        self._owners: dict[str, CamV2Owner] = {}
        self._arenas: dict[str, dict[str, torch.Tensor]] = {}
        self._pa_selection: tuple[int, torch.Tensor] | None = None
        self._slice_path: str | None = None
        self._poll_timestamps: torch.Tensor | None = None

    def _bind_source_limits(self) -> None:
        # Only the protocol adapter knows which wire layout owns this source.
        # The F endpoint consumes both layouts, never dispatches on either.
        if self.pd_role == _PA:
            self.dispatch_limits = DispatchLimits(
                self.pa_window_count,
                self.pa_window_count,
                min(self.capacity, CAM_V2_SOURCE_ROWS),
                self.pa_round_tokens,
            )
        elif self.pd_role == _DA:
            self.dispatch_limits = DispatchLimits(
                self.da_window_count,
                self.da_window_count,
                self.capacity,
                DA_WINDOW_TOKENS,
            )

    @property
    def da_rows(self) -> int:
        # The reference scheduler can coalesce both slots for two windows.
        # With three windows it selects only one slot index per transaction.
        slots = 2 if self.da_window_count == 2 else 1
        sources = self._source_masks[_DA].bit_count()
        if not sources:
            return 0
        rows = sources * slots * DA_WINDOW_TOKENS * self.topk
        padding = self.topology.expert_per_rank * (EXPERT_ALIGNMENT - 1)
        return (
            (rows + padding + EXPERT_ALIGNMENT - 1)
            // EXPERT_ALIGNMENT
            * EXPERT_ALIGNMENT
        )

    @property
    def persistent_da_rows(self) -> int:
        """Bound the Persistent consumer, without shrinking registered DA windows."""
        if os.getenv("AFD_V41_COMPACT_DA_FFN") != "1":
            return self.da_rows
        # BatchPoll::take_da checks per-expert padding before coalescing
        # publications. One complete publication must always fit on its own.
        member = DA_WINDOW_TOKENS * self.topk
        reserve = self.topology.expert_per_rank * EXPERT_ALIGNMENT
        return min(self.da_rows, member + reserve)

    def allocation_signature(self, hccl_mib: str) -> tuple[int | str, ...]:
        # Each Attention role negotiates its own window count at startup.
        return (
            CAM_V2_SOURCE_ROWS,
            hccl_mib,
            self.pa_comm_round_tokens,
            self.pa_round_tokens,
            self.pa_rows,
            self._source_masks[_PA],
            self._source_masks[_DA],
            int(self.independent_pa),
            self.dp_width,
            self.transport_ranks,
            self.topology.attn_size,
            "logical_experts_role_table_v3",
            *(("persistent_pd",) if self.persistent_pd else ()),
            "mxfp8" if self.dispatch_fp8 else "bf16",
        )

    def initialize(self, device: str, group_name: str) -> None:
        mode = self.startup.mode.lower()
        if mode not in ("eager", "full", "full_decode_only", "graph"):
            raise ValueError(f"CAM V2 PD does not support startup mode {self.startup.mode!r}")
        from afd_plugin import _C_ascend

        _configure_provider()
        self.device = torch.device(device)
        self.group = group_name
        self.ops = torch.ops.afd_ascend
        self.comm_ops = torch.ops.afd_async_op_lib
        self.stream = torch.npu.current_stream(device)
        if self.pd_role in (_PA, _DA):
            self.prepare_force_eplb()
        self.store = self.startup._store
        if self.store is None or not self.startup.layer_ids:
            raise RuntimeError("CAM V2 PD requires a negotiated store and layer table")
        self.layers = self.startup.layer_ids
        if len(self.layers) > CAM_V2_MAX_LAYERS:
            raise ValueError(f"CAM V2 supports up to {CAM_V2_MAX_LAYERS} MoE layers")
        self.layer_slot = {layer: slot for slot, layer in enumerate(self.layers)}
        if self.startup.da_window_count is not None:
            self.da_window_count = self.startup.da_window_count
        self.pa_window_count = getattr(self.startup, "pa_window_count", 1)
        if self.pa_window_count != 1 and (
            self.pa_window_count != 2
            or self.da_window_count > 2
            or not self.persistent_pd
            or self.dp_width != 1
            or (self.pd_role == _PA and not self._use_graph_cam_ops())
        ):
            raise ValueError("Invalid CAM V2 dual PA owner plan")
        self._bind_source_limits()
        t = self.topology
        for path, windows in ((_PA, self.pa_window_count), (_DA, self.da_window_count)):
            mask = self._source_masks[path]
            if not mask or self.pd_role not in (path, "shared_ffn"):
                continue
            pa_mode = path == _PA
            owner = _C_ascend.CamV2Owner.create(
                self.store,
                f"flash-pd-{self.startup.session_epoch}-{path}",
                self.transport_rank,
                self.transport_ranks,
                self.dispatch_fp8,
                CAM_V2_TIMEOUT_SECONDS,
                False,
                windows,
                1,
                pa_mode,
                mask if pa_mode else 0,
                mask,
                False,
                self.hidden,
                self.routed_experts,
                self.topk,
                self.dp_width,
            )
            self._owners[path] = owner
            owner.wait_peer_ready(self.store)
            audit = owner.audit()
            capacity = DA_WINDOW_TOKENS if path == _DA else CAM_V2_SOURCE_ROWS
            if (
                audit["network_layer"] != network_layer()
                or audit["capacity"] != capacity
                or not audit["logical_expert_ids"]
                or (audit["hidden"], audit["routed_experts"], audit["top_k"])
                != (self.hidden, self.routed_experts, self.topk)
            ):
                raise RuntimeError(f"CAM V2 PD owner geometry mismatch: {audit}")
            if self.dispatch_fp8:
                if not audit["dispatch_fp8"]:
                    raise RuntimeError("The peer did not negotiate MXFP8 dispatch")
                cam_logger.info(
                    "CAM V2 MXFP8 owner rank=%d path=%s registered_bytes=%d",
                    t.world_rank,
                    path,
                    audit["arena_bytes"],
                )
            self._arenas[path] = owner.tensors(slot=0)
            if path == _DA:
                self._bind_da_arenas(owner, self._arenas[path], audit)
            else:
                self._pa_arenas = self._role_arenas(
                    owner, self._arenas[path], audit, windows, "PA"
                )
            cam_logger.info(
                "CAM V2 PD transport registered path=%s role=%s rank=%d "
                "physical_device=%d network_layer=%d windows=%d rows=%d",
                path,
                self.pd_role,
                t.world_rank,
                audit["physical_device"],
                audit["network_layer"],
                windows,
                capacity,
            )
        if _PA in self._arenas and _DA in self._arenas:
            pa, da = self._arenas[_PA], self._arenas[_DA]
            if (
                pa["buffer"].data_ptr() == da["buffer"].data_ptr()
                or pa["workspace"].data_ptr() == da["workspace"].data_ptr()
            ):
                raise RuntimeError("CAM V2 PD owners overlap")
        active = (
            next(iter(self._arenas)) if self.pd_role == "shared_ffn" else self.pd_role
        )
        self.owner, self.arena = self._owners[active], self._arenas[active]
        self.sf = torch.empty((1, 1), dtype=torch.int16, device=self.device)
        if self.pd_role == "shared_ffn" and not self.persistent_pd:
            self._poll_timestamps = torch.zeros(
                _POLL_TIMESTAMP_WORDS, dtype=torch.int64, device=self.device
            )

    def prepare_megaffn_service(
        self, layer_ids: tuple[int, ...], local_experts: int, device: torch.device
    ):
        from afd_plugin.connectors.npu.async_cam import MegaFFNServiceBinding

        if self.service_leased:
            raise RuntimeError("CAM V2 registered resources are already leased")
        if (
            not self.persistent_pd
            or self.pd_role != "shared_ffn"
            or self._closing
            or self.receiver_finished
            or set(self._owners) != {_PA, _DA}
            or self._owners[_PA] is self._owners[_DA]
            or set(self._arenas) != {_PA, _DA}
            or len(self._da_arenas) != self.da_window_count
            or device != self.device
            or tuple(layer_ids) != self.layers
            or local_experts != self.topology.expert_per_rank
        ):
            raise ValueError(
                "CAM V2 Persistent requires matching registered PA and DA owners"
            )
        # Lazy import keeps V1 and native CAM independent of BlockRT.
        from blockrt.models.mega_ffn.cam_service import RegisteredPD, RegisteredRole

        if self.pa_window_count == 2:
            from blockrt.models.mega_ffn import cam_service

            if getattr(cam_service, "PA_LANE_VERSION", None) != 1:
                raise ValueError("MegaFFN does not support CAM V2 dual PA windows")
        self._check_owner()
        roles = []
        da_rows = self.persistent_da_rows
        if da_rows != self.da_rows:
            cam_logger.info(
                "Persistent CAM V2 DA rows=%d full=%d", da_rows, self.da_rows
            )
        for path, rows in ((_PA, self.pa_rows), (_DA, da_rows)):
            owner = self._owners[path]
            mask = self._source_masks[path]
            audit = owner.audit()
            if audit["role_source_mask"] != mask or audit["dispatch_fp8"]:
                raise ValueError(
                    f"CAM V2 {path} owner differs from negotiated transport"
                )
            roles.append(
                RegisteredRole(
                    owner,
                    self._arenas[path],
                    rows,
                    self._da_mask(mask) if path == _DA else mask,
                    audit["window_count"],
                    audit["window_stride_bytes"],
                    audit["control_offset"],
                    audit["return_control_offset"],
                    audit["buffer_offset"],
                )
            )
        binding = RegisteredPD(
            roles[0],
            roles[1],
            self.transport_rank,
            self.source_slots,
            self.topology.ffn_size,
        )
        self.service_leased = True
        return MegaFFNServiceBinding(
            binding, self.group, self.topk, self.topology.role_rank, self.device
        )

    def _check_owner(self) -> None:
        for path, owner in self._owners.items():
            if status := owner.last_error():
                raise RuntimeError(
                    f"CAM V2 PD {path} failed with device status {status}"
                )

    def dispatch(
        self,
        context: AFDTransferContext,
        x: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        valid_rows: int,
    ) -> None:
        if self._closing:
            raise RuntimeError("CAM V2 PD source is closing")
        self._require_usable_attention()
        if self.pd_role == "da":
            super().dispatch(context, x, indices, weights, valid_rows)
            return
        stage = context.metadata.stage_idx
        window = 0 if self.pa_window_count == 1 else stage
        if (
            self.pd_role != "pa"
            or stage < 0
            or window >= self.pa_window_count
            or window in self._pa_pending
        ):
            raise RuntimeError("CAM V2 PD cannot dispatch this PA source invocation")
        rows = x.size(0)
        if (
            x.shape != (rows, self.hidden)
            or x.dtype != torch.bfloat16
            or not 0 <= valid_rows <= rows <= self.capacity
        ):
            raise ValueError("Invalid CAM V2 PA activation matrix or source extent")
        if indices.shape != (rows, self.topk) or weights.shape != indices.shape:
            raise ValueError("CAM V2 PA routes must match the source rows")
        current = torch.npu.current_stream(self.device)
        if current != self.stream:
            self.stream.wait_stream(current)
            for tensor in (x, indices, weights):
                tensor.record_stream(self.stream)
        with torch.npu.stream(self.stream):
            # A TP group must publish the same number of generations on
            # every rank. A partial final shard still takes part in the last
            # round, but its padding must not create any expert routes.
            if rows:
                x_input = x.contiguous()
                topk = self.dispatch_ids(indices, valid_rows)
                weights = weights.contiguous()
            else:
                x_input = x.new_zeros((1, self.hidden))
                topk = indices.new_full((1, self.topk), -1)
                weights = weights.new_zeros((1, self.topk))
            a = self._pa_arenas[window] if self.pa_window_count > 1 else self.arena
            generation = 1 + self.sequence * self._pa_span
            wire = self.dispatch_operands(x_input)
            if self._use_graph_cam_ops():
                if self.dispatch_fp8:
                    raise RuntimeError(
                        "CAM V2 graph ops currently require BF16 dispatch"
                    )
                self.ensure_graph_txn_state(
                    self.device,
                    num_windows=self.pa_window_count,
                    num_stages=stage + 1,
                )
                if not torch.npu.is_current_stream_capturing():
                    self._graph_valid_tokens[stage].fill_(valid_rows)
                dispatch_op = getattr(
                    self.ops,
                    "afd_cam_v2_dispatch_send_graph",
                    None,
                )
                if dispatch_op is None:
                    raise RuntimeError(
                        "afd_cam_v2_dispatch_send_graph is not loaded"
                    )
                scratch = dispatch_op(
                    x_input,
                    self.sf,
                    topk,
                    weights,
                    a["buffer"],
                    a["workspace"],
                    a["device_context"],
                    a["control"],
                    self._graph_issue_domain,
                    self._graph_txn_cells[window],
                    self._graph_valid_tokens[stage],
                    self.transport_ranks,
                    self.transport_rank,
                    rows,
                    0,
                    0,
                    1,
                    self.layer_slot[context.metadata.layer_idx],
                    self.pa_round_tokens,
                )
            else:
                scratch = self.comm_ops.afd_async_dispatch_send_arch35_v2(
                    *wire,
                    topk,
                    weights,
                    a["buffer"],
                    a["workspace"],
                    a["device_context"],
                    a["control"],
                    a["slot_credit"],
                    self.transport_ranks,
                    self.transport_rank,
                    rows,
                    generation,
                    self.layer_slot[context.metadata.layer_idx],
                    self.pa_round_tokens,
                )
            self._pa_pending[window] = CamV2Source(
                context,
                x_input,
                topk,
                weights,
                scratch,
                generation,
                valid_rows,
                rows,
                window=window,
                wire=wire if self.dispatch_fp8 else None,
                consumer_stream=current,
            )
            self.sequence += 1

    def combine(self, stage: int, context: AFDTransferContext | None) -> torch.Tensor:
        if self.pd_role == "da":
            return super().combine(stage, context)
        window = 0 if self.pa_window_count == 1 else stage
        pending = self._pa_pending.get(window)
        if (
            pending is None
            or pending.window != window
            or pending.context.metadata.stage_idx != stage
            or (context is not None and pending.context is not context)
        ):
            raise RuntimeError("CAM V2 PD return has no matching PA source batch")
        t = self.topology
        a = self._pa_arenas[window] if self.pa_window_count > 1 else self.arena
        with torch.npu.stream(self.stream):
            if self._use_graph_cam_ops():
                self.ensure_graph_txn_state(
                    self.device,
                    num_windows=self.pa_window_count,
                    num_stages=stage + 1,
                )
                combine_op = getattr(
                    self.ops,
                    "afd_cam_v2_combine_recv_graph",
                    None,
                )
                if combine_op is None:
                    raise RuntimeError(
                        "afd_cam_v2_combine_recv_graph is not loaded"
                    )
                values, _ = combine_op(
                    pending.indices,
                    a["buffer"],
                    a["device_context"],
                    a["return_control"],
                    self._graph_txn_cells[window],
                    self.transport_ranks,
                    self.transport_rank,
                    pending.output_rows,
                    (1 << t.ffn_size) - 1,
                    0,
                    self.pa_round_tokens,
                )
            else:
                values, _ = self.comm_ops.afd_async_combine_recv_arch35_v2(
                    pending.indices,
                    a["buffer"],
                    a["device_context"],
                    a["return_control"],
                    a["slot_credit"],
                    self.transport_ranks,
                    self.transport_rank,
                    pending.output_rows,
                    (1 << t.ffn_size) - 1,
                    pending.generation,
                    self.pa_round_tokens,
                )
            output = pending.restore_output(values)
        # A DBO peer can submit CR to free the shared PA window. Fence the
        # stream that consumes the result, not the thread executing the hook.
        self._submit_attention_return(output, pending.consumer_stream)
        del self._pa_pending[window]
        return output

    def _select(self) -> tuple[str, int, torch.Tensor] | None:
        if self._pa_selection is not None:
            return (_PA, *self._pa_selection)
        fallback = next(iter(self._arenas.values()))
        pa = self._arenas.get(_PA, fallback)
        da = self._arenas.get(_DA, fallback)
        pa_mask = self._source_masks[_PA] if _PA in self._arenas else 0
        da_mask = self._da_mask(self._source_masks[_DA]) if _DA in self._arenas else 0
        policy = (self.transport_ranks, pa_mask, da_mask, len(self.layers))
        poll = self.ops.cam_afd_ffn_poll_timestamp_v2(
            pa["control"],
            pa["workspace"],
            da["control"],
            da["workspace"],
            self._poll_timestamps,
            *policy,
        )
        _, pick = self.ops.cam_afd_ffn_reference_scheduler_v2(
            pa["workspace"],
            da["workspace"],
            poll,
            *policy,
            self.da_rows,
        )
        generation, selected, status, _, da_selected = pick.tolist()
        if status == 0:
            return None
        if status != 1 or generation <= 0 or not selected or da_selected not in (0, 1):
            raise RuntimeError(
                f"CAM V2 reference Scheduler returned invalid pick {pick.tolist()}"
            )
        model_layer = pick[3:4]
        if da_selected:
            return (_DA, generation, model_layer)
        self._pa_selection = (generation, model_layer)
        return (_PA, *self._pa_selection)

    def receive(self, *, wait: bool) -> AFDA2FTransferPayload | None:
        if self.persistent_pd:
            raise RuntimeError("CAM V2 Persistent owns Poll and receive")
        if self.pd_role != "shared_ffn" or self.current_slice is not None:
            raise RuntimeError("CAM V2 PD receive requires an idle shared FFN slice")
        t = self.topology
        deadline = monotonic() + CAM_V2_TIMEOUT_SECONDS
        with torch.npu.stream(self.stream):
            while True:
                self.startup.check_failure()
                selection = self._select()
                if selection is not None:
                    break
                if not wait:
                    return None
                if monotonic() >= deadline:
                    raise TimeoutError(
                        "CAM V2 PD timed out waiting for either Attention role"
                    )
            path, generation, index = selection
            a = self._arenas[path]
            rank_prefix = torch.empty(
                2 * self.source_slots, device=self.device, dtype=torch.int32
            )
            expert_prefix = torch.empty(
                t.expert_per_rank, device=self.device, dtype=torch.int32
            )
            args = (
                a["buffer"],
                a["workspace"],
                rank_prefix,
                expert_prefix,
                a["device_context"],
                a["control"],
            )
            # If DR rejects a selected transaction before writing group counts,
            # the asynchronous compute path must still see a safe empty group list.
            groups = torch.zeros(
                t.expert_per_rank, device=self.device, dtype=torch.int64
            )
            rows = self.pa_rows if path == _PA else self.da_rows
            mode = CamV2SourceMode.PREFILL if path == _PA else CamV2SourceMode.DECODE
            hidden, sf, weights, metadata = (
                self.comm_ops.afd_async_dispatch_recv_arch35_v2(
                    *args,
                    groups,
                    self.transport_ranks,
                    self.transport_rank,
                    rows,
                    self.dispatch_fp8,
                    mode,
                )
            )
            state = CamV2Slice(
                generation,
                0,
                (),
                rank_prefix,
                weights,
                metadata,
                index,
                groups,
                dispatch_scale=sf if self.dispatch_fp8 else None,
            )
            self._slice_path = path
            self.current_slice = AFDTransferContext(
                AFDTransferMetadata(-1, 0, [rows]), state
            )
        current = torch.npu.current_stream(self.device)
        if current != self.stream:
            current.wait_stream(self.stream)
            hidden.record_stream(current)
            groups.record_stream(current)
            index.record_stream(current)
            if self.dispatch_fp8:
                sf.record_stream(current)
        return AFDA2FTransferPayload(hidden, self.current_slice)

    def poll_experts(self) -> RegisteredExpertBatch | None:
        payload = self.receive(wait=False)
        if payload is None:
            return None
        state = payload.context.states
        assert isinstance(state, CamV2Slice)
        # Layered GMM already returns storage in the layout CombineSend consumes.
        return RegisteredExpertBatch(
            payload.context, payload.hidden_states, state.groups, None
        )

    def send_ffn(self, result: torch.Tensor, context: AFDTransferContext) -> None:
        state = context.states
        path = self._slice_path
        if (
            context is not self.current_slice
            or not isinstance(state, CamV2Slice)
            or path not in (_PA, _DA)
        ):
            raise RuntimeError("CAM V2 PD CS has no matching frozen slice")
        rows = context.metadata.total_tokens
        if result.shape != (rows, self.hidden) or result.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 rows for the CAM V2 PD return")
        current = torch.npu.current_stream(self.device)
        if current != self.stream:
            self.stream.wait_stream(current)
            result.record_stream(self.stream)
        a = self._arenas[path]
        with torch.npu.stream(self.stream):
            from afd_plugin.model_executor.ffn.npu.cam_v2_preweight import (
                apply_route_weights,
            )

            weighted = torch.empty_like(result)
            assert state.device_group_list is not None
            apply_route_weights(
                result, state.weights, state.device_group_list, weighted
            )
            args = (
                weighted,
                state.weights,
                state.metadata,
                state.rank_prefix,
                a["buffer"],
                a["workspace"],
                a["device_context"],
                a["return_control"],
                self.transport_ranks,
                self.transport_rank,
            )
            if path == _PA:
                self.comm_ops.afd_async_combine_send_arch35_v2(
                    *args, CamV2SourceMode.PREFILL
                )
                active_generation, _, phase = _control_view(
                    a["workspace"], _ACTIVE, 24, torch.int64
                ).tolist()
                if active_generation != state.transaction or phase not in (
                    _RETIRED,
                    _NEXT_PIECE,
                ):
                    raise RuntimeError(
                        f"CAM V2 PD PA CS failed to commit "
                        f"generation {state.transaction}"
                    )
                if phase == _RETIRED:
                    self._pa_selection = None
            else:
                self.comm_ops.afd_async_combine_send_arch35_v2(
                    *args, CamV2SourceMode.DECODE
                )
                self.stream.synchronize()
            self._check_owner()
        self._slice_path = None
        self.current_slice = None

    def keep_serving(self, shutdown_requested: bool) -> bool:
        return self._pa_selection is not None or super().keep_serving(
            shutdown_requested
        )

    def after_step(self) -> None:
        if self.persistent_pd:
            self._check_owner()

    def finish_receiver(self) -> None:
        if self.service_leased:
            raise RuntimeError("Stop Persistent before publishing receiver shutdown")
        if self._pa_selection is not None:
            raise RuntimeError(
                "Outstanding PA pieces during CAM V2 PD receiver shutdown"
            )
        super().finish_receiver()

    def prepare_close(self, initialized: bool) -> None:
        if self.service_leased:
            raise RuntimeError("Stop Persistent before closing CAM V2 owners")
        if not self._owners:
            return
        self._closing = True
        if (
            self.has_pending_attention
            or self._attention_step_active
            or self.current_slice is not None
            or self._pa_selection is not None
        ):
            raise RuntimeError("Outstanding CAM V2 PD transaction during shutdown")
        t = self.topology
        if initialized and t.world_rank < t.attn_size:
            self.stream.synchronize()
            self._check_owner()
            self.startup._publish("native_a5_source_quiet")
            self.startup._wait(
                self.startup._keys(
                    "native_a5_receiver_stopped", range(t.attn_size, t.world_size)
                )
            )
        elif initialized and not self.receiver_finished:
            # No receiver exists if one of the F starts failed. Never skip the
            # normal quiet handshake once all F ranks could have admitted work.
            if not (self.persistent_pd and self.startup.failed_before_service_ready()):
                raise RuntimeError("CAM V2 PD receiver must exit before owner shutdown")
            self.stream.synchronize()
        for arena in (*self._pa_arenas, *self._da_arenas):
            arena.clear()
        self._pa_arenas = ()
        self._da_arenas = ()
        for arena in self._arenas.values():
            arena.clear()
        for path in (_DA, _PA):
            owner = self._owners.get(path)
            if owner is not None:
                owner.close(self.store)
                del self._owners[path]
        self.owner = None
        cam_logger.info("CAM V2 PD role owners released rank=%d", t.world_rank)
