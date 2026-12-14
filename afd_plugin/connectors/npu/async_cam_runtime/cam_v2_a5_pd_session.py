# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Sequential PA-to-DA Flash pilot with one set of shared FFN model weights."""

from __future__ import annotations

import os
from decimal import Decimal, InvalidOperation
from time import monotonic, monotonic_ns
from typing import TYPE_CHECKING

import torch

from afd_plugin.connectors.metadata import (
    AFDA2FTransferPayload,
    AFDTransferContext,
    AFDTransferMetadata,
)
from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_session import (
    CAM_V2_ACTIVE_EXPERTS,
    CAM_V2_SOURCE_ROWS,
    CAM_V2_TIMEOUT_SECONDS,
    EXPERT_ALIGNMENT,
    CamV2A5Session,
    CamV2Slice,
    CamV2Source,
    CamV2SourceMode,
    cam_logger,
)
from afd_plugin.connectors.npu.async_cam_runtime.transaction_layout import LayerRows
from afd_plugin.distributed.cam_v2_pd import (
    DA_MAX_WINDOWS,
    DA_WINDOW_TOKENS,
    DA_WINDOWS,
    CamV2PDRole,
    cam_v2_independent_pa_sources,
    cam_v2_role_source_masks,
    cam_v2_role_windows_enabled,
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
_PIECE = _ACTIVE + 128
_PIECE_PHYSICAL_ROWS = _PIECE + 72
_RETIRED = 3
_MATERIALIZED = 5
_NEXT_PIECE = 6
_PA = "pa"
_DA = "da"
# Observation is eight uint64 words for each source in each PA/DA window.
_POLL_TIMESTAMP_WORDS = (1 + DA_MAX_WINDOWS) * 4 * 8
_PA_FACTOR = "AFD_CAM_V2_A5_PA_COMPUTE_CAPACITY_FACTOR"
_PA_ROWS = "AFD_CAM_V2_A5_PA_QALLOC"


def _control_view(
    workspace: torch.Tensor, byte_offset: int, size: int, dtype: torch.dtype
) -> torch.Tensor:
    return workspace[byte_offset : byte_offset + size].view(dtype)


def _reference_capacity(
    source_rows: int, topk: int, ffn_ranks: int, pa_ranks: int
) -> int:
    # The device planner still fits whole tokens including expert padding.
    # Use the exact ratio so an aligned boundary never gains an extra tile.
    try:
        factor = Decimal(os.environ.get(_PA_FACTOR, "1.2"))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid {_PA_FACTOR}") from exc
    if not factor.is_finite() or not 1 <= factor <= topk:
        raise ValueError(f"{_PA_FACTOR} must be between 1 and topk ({topk})")
    mul, div = factor.as_integer_ratio()
    numerator = pa_ranks * source_rows * topk * mul
    denominator = ffn_ranks * div * EXPERT_ALIGNMENT
    return (numerator + denominator - 1) // denominator * EXPERT_ALIGNMENT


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
        backend_rows: int,
        *,
        pd_role: CamV2PDRole,
        da_window_count: int = DA_WINDOWS,
    ) -> None:
        super().__init__(startup, topology, hidden, topk, capacity, tp, backend_rows)
        self.pd_role = pd_role
        self.role_windows = cam_v2_role_windows_enabled()
        if not 1 <= da_window_count <= DA_MAX_WINDOWS:
            raise ValueError(
                f"CAM V2 DA requires between 1 and {DA_MAX_WINDOWS} windows"
            )
        if da_window_count != DA_WINDOWS and not (
            self.role_windows and self.da_dual_enabled
        ):
            raise ValueError("Custom DA window counts require compact role windows")
        self.da_window_count = da_window_count
        self.independent_pa = cam_v2_independent_pa_sources(topology.attn_size)
        pa_mask, da_mask = cam_v2_role_source_masks(topology.attn_size)
        self._source_masks = {_PA: pa_mask, _DA: da_mask}
        if pd_role != "shared_ffn" and not self._source_masks[pd_role]:
            raise ValueError(f"CAM V2 PD role {pd_role} is disabled")
        if self.role_windows and da_mask and not self.da_dual_enabled:
            raise ValueError("Compact DA requires AFD_CAM_V2_A5_DA_DUAL_WINDOW=1")
        if self.role_windows and pd_role == _DA:
            self.capacity = min(self.capacity, DA_WINDOW_TOKENS)
        self._trace_enabled = os.environ.get("AFD_CAM_V2_A5_PD_TRACE") == "1"
        self.device_layered = os.environ.get("AFD_CAM_V2_A5_DEVICE_LAYERED") == "1"
        self.dispatch_fp8 = os.environ.get("AFD_CAM_V2_A5_DISPATCH_FP8") == "1"
        if self.dispatch_fp8 and not (self.device_layered and self.role_windows):
            raise ValueError(
                "FP8 dispatch requires compact windows and device layer selection"
            )
        self.pa_round_tokens = int(
            os.environ.get("AFD_CAM_V2_A5_PA_ROUND_TOKENS", str(CAM_V2_SOURCE_ROWS))
        )
        minimum_rows = topk * EXPERT_ALIGNMENT
        if _PA_FACTOR in os.environ and _PA_ROWS in os.environ:
            raise ValueError(f"Configure only one of {_PA_FACTOR} and {_PA_ROWS}")
        # Independent DPs never share a PA transaction. Keep existing default
        # allocations unchanged unless the deployment opts in to a factor.
        pa_members = pa_mask.bit_count()
        if self.independent_pa and _PA_FACTOR in os.environ:
            pa_members = 1
        default_rows = min(
            self.qalloc,
            max(
                minimum_rows,
                _reference_capacity(
                    self.pa_round_tokens, topk, topology.ffn_size, pa_members
                ),
            ),
        )
        self.pa_rows = int(os.environ.get(_PA_ROWS, str(default_rows)))
        if not 1 <= self.pa_round_tokens <= CAM_V2_SOURCE_ROWS:
            raise ValueError(
                "PA round tokens must be in the configured Native source window"
            )
        if (
            not minimum_rows <= self.pa_rows <= self.qalloc
            or self.pa_rows % EXPERT_ALIGNMENT
        ):
            raise ValueError(
                "PA Q_alloc must fit one token's aligned routes "
                "and the eager FFN budget"
            )
        self._pa_span = (
            CAM_V2_SOURCE_ROWS + self.pa_round_tokens - 1
        ) // self.pa_round_tokens
        self._owners: dict[str, CamV2Owner] = {}
        self._pa_shadow_written = False
        self._arenas: dict[str, dict[str, torch.Tensor]] = {}
        self._pa_selection: tuple[int, torch.Tensor] | None = None
        self._slice_path: str | None = None
        self._poll_timestamps: torch.Tensor | None = None

    def allocation_signature(self, hccl_mib: str) -> tuple[int | str, ...]:
        signature = super().allocation_signature(hccl_mib) + (
            self.pa_round_tokens,
            self.pa_rows,
            int(self.role_windows),
            self._source_masks[_PA],
            self._source_masks[_DA],
            int(self.independent_pa),
        )
        return signature + ("mxfp8",) if self.dispatch_fp8 else signature

    def initialize(self, device: str, group_name: str) -> None:
        if self.startup.mode != "eager":
            raise ValueError("CAM V2 PD requires eager execution")
        from afd_plugin import _C_ascend

        provider = os.environ.get("AFD_CAM_V2_OPAPI_LIB_PATH", "")
        if not os.path.isfile(provider):
            raise RuntimeError(
                "AFD_CAM_V2_OPAPI_LIB_PATH must point to the native-only PD provider"
            )
        self.device = torch.device(device)
        self.ops = torch.ops.afd_ascend
        self.comm_ops = torch.ops.afd_async_op_lib
        self.stream = torch.npu.current_stream(device)
        self.store = self.startup._store
        if self.store is None or not self.startup.layer_ids:
            raise RuntimeError("CAM V2 PD requires a negotiated store and layer table")
        self.layers = self.startup.layer_ids
        self.layer_slot = {layer: slot for slot, layer in enumerate(self.layers)}
        if self.startup.da_window_count is not None:
            self.da_window_count = self.startup.da_window_count
        t = self.topology
        for path, windows in ((_PA, 1), (_DA, self.da_window_count)):
            mask = self._source_masks[path]
            if self.role_windows and (
                not mask or self.pd_role not in (path, "shared_ffn")
            ):
                continue
            pa_mode = path == _PA
            owner = _C_ascend.CamV2Owner.create(
                self.store,
                f"flash-pd-{self.startup.session_epoch}-{path}",
                t.world_rank,
                t.world_size,
                self.dispatch_fp8,
                CAM_V2_TIMEOUT_SECONDS,
                False,
                windows,
                1,
                pa_mode,
                mask if pa_mode else 0,
                mask if self.role_windows else 0,
                self.independent_pa and pa_mode,
            )
            self._owners[path] = owner
            owner.wait_peer_ready(self.store)
            audit = owner.audit()
            capacity = (
                DA_WINDOW_TOKENS
                if self.role_windows and path == _DA
                else CAM_V2_SOURCE_ROWS
            )
            if audit["network_layer"] != 1 or audit["capacity"] != capacity:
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
            if path == _DA and self.da_dual_enabled:
                self._bind_da_arenas(owner, self._arenas[path], audit)
            cam_logger.info(
                "CAM V2 PD transport registered path=%s role=%s rank=%d "
                "physical_device=%d network_layer=%d",
                path,
                self.pd_role,
                t.world_rank,
                audit["physical_device"],
                audit["network_layer"],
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
        if not self.role_windows and self.pd_role == "shared_ffn":
            active = _DA
        self.owner, self.arena = self._owners[active], self._arenas[active]
        self.sf = torch.empty((1, 1), dtype=torch.int16, device=self.device)
        if (
            self.pd_role == "shared_ffn"
            and self.role_windows
            and (os.environ.get("AFD_CAM_V2_A5_REFERENCE_SCHEDULER", "1") == "1")
        ):
            self._poll_timestamps = torch.zeros(
                _POLL_TIMESTAMP_WORDS, dtype=torch.int64, device=self.device
            )

    @property
    def source_uses_da_windows(self) -> bool:
        return self.da_dual_enabled and self.pd_role == _DA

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
        if self.pd_role == "da":
            super().dispatch(context, x, indices, weights, valid_rows)
            return
        if self.pd_role != "pa" or self._cam_v2_pending is not None:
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
        with torch.npu.stream(self.stream):
            if valid_rows:
                x_input = x[:valid_rows].contiguous()
                active = indices[:valid_rows]
                topk = torch.where(active >= 0, active + CAM_V2_ACTIVE_EXPERTS, active)
                weights = weights[:valid_rows].contiguous()
            else:
                x_input = x.new_zeros((1, self.hidden))
                topk = indices.new_full((1, self.topk), -1)
                weights = weights.new_zeros((1, self.topk))
            t, a = self.topology, self.arena
            generation = 1 + self.sequence * self._pa_span
            wire = self.dispatch_operands(x_input)
            scratch = self.comm_ops.afd_async_dispatch_send_arch35_v2(
                *wire,
                topk,
                weights,
                a["buffer"],
                a["workspace"],
                a["device_context"],
                a["control"],
                a["slot_credit"],
                t.world_size,
                t.world_rank,
                valid_rows,
                generation,
                self.layer_slot[context.metadata.layer_idx],
                self.pa_round_tokens,
            )
            self._cam_v2_pending = CamV2Source(
                context,
                x_input,
                topk,
                weights,
                scratch,
                generation,
                valid_rows,
                rows,
                wire=wire if self.dispatch_fp8 else None,
            )
            self.sequence += 1

    def _trace_source(self, path: str, pending: CamV2Source) -> None:
        if self._trace_enabled:
            quantum = self.pa_round_tokens if path == _PA else CAM_V2_SOURCE_ROWS
            rounds = 1 + max(0, pending.logical_rows - 1) // quantum
            cam_logger.info(
                "CAM V2 PD trace source_done role=%s rank=%d generation=%d "
                "rows=%d rounds=%d at_ns=%d",
                path,
                self.topology.world_rank,
                pending.generation,
                pending.logical_rows,
                rounds,
                monotonic_ns(),
            )

    def combine(self, stage: int, context: AFDTransferContext | None) -> torch.Tensor:
        if self.pd_role == "da":
            da_source = self._source_for_combine(stage, context)
            output = super().combine(stage, context)
            self._trace_source(_DA, da_source)
            return output
        pending = self._cam_v2_pending
        if (
            pending is None
            or pending.context.metadata.stage_idx != stage
            or (context is not None and pending.context is not context)
        ):
            raise RuntimeError("CAM V2 PD return has no matching PA source batch")
        t, a = self.topology, self.arena
        with torch.npu.stream(self.stream):
            values, _ = self.comm_ops.afd_async_combine_recv_arch35_v2(
                pending.indices,
                a["buffer"],
                a["device_context"],
                a["return_control"],
                a["slot_credit"],
                t.world_size,
                t.world_rank,
                pending.logical_rows,
                (1 << t.ffn_size) - 1,
                pending.generation,
                self.pa_round_tokens,
            )
            if pending.output_rows == pending.logical_rows:
                output = values[: pending.output_rows]
            else:
                output = values.new_zeros((pending.output_rows, self.hidden))
                output[: pending.logical_rows].copy_(values[: pending.logical_rows])
            self.stream.synchronize()
            self._check_owner()
            self._cam_v2_pending = None
        current = torch.npu.current_stream(self.device)
        if current != self.stream:
            current.wait_stream(self.stream)
        self._trace_source(_PA, pending)
        shadow = os.environ.get("AFD_CAM_V2_PD_SHADOW_DIR")
        if (
            shadow
            and not self._pa_shadow_written
            and os.path.isfile(os.path.join(shadow, "trace.enabled"))
        ):
            import numpy as np

            rows = pending.logical_rows
            np.savez(
                os.path.join(shadow, f"A{t.world_rank}-g{pending.generation}.npz"),
                x=pending.x[:rows].view(torch.uint16).cpu().numpy(),
                topk=pending.indices[:rows].cpu().numpy(),
                weights=pending.weights[:rows].cpu().numpy(),
                output=output[:rows].view(torch.uint16).cpu().numpy(),
                generation=pending.generation,
                model_layer=pending.context.metadata.layer_idx,
            )
            self._pa_shadow_written = True
        return output

    def _select_reference(self) -> tuple[str, int, torch.Tensor, str] | None:
        fallback = next(iter(self._arenas.values()))
        pa = self._arenas.get(_PA, fallback)
        da = self._arenas.get(_DA, fallback)
        pa_mask = self._source_masks[_PA] if _PA in self._arenas else 0
        da_mask = self._da_mask(self._source_masks[_DA]) if _DA in self._arenas else 0
        policy = (self.topology.world_size, pa_mask, da_mask, len(self.layers))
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
            self.qalloc,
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
            return (_DA, generation, model_layer, "")
        self._pa_selection = (generation, model_layer)
        return (_PA, *self._pa_selection, "")

    def _select(self) -> tuple[str, int, torch.Tensor, str] | None:
        if self._pa_selection is not None:
            return (_PA, *self._pa_selection, "")
        if self._poll_timestamps is not None:
            return self._select_reference()
        t = self.topology
        for path, rows in ((_DA, self.qalloc), (_PA, 0)):
            if path not in self._arenas:
                continue
            mask = self._source_masks[path]
            if path == _DA:
                mask = self._da_mask(mask)
            a = self._arenas[path]
            observation = self.ops.afd_ffn_poll_v2(a["control"], t.world_size)
            picked, model_layer = self.ops.afd_ffn_scheduler_layered_v2(
                a["control"],
                a["workspace"],
                observation,
                t.world_size,
                t.world_rank,
                mask,
                rows,
                len(self.layers),
            )
            generation, selected, _, status = picked.tolist()
            if status == 1:
                if generation <= 0 or selected == 0 or selected & ~mask:
                    raise RuntimeError(
                        f"CAM V2 PD {path} returned invalid source membership"
                    )
                if path == _PA:
                    # The PA layer stays frozen across pieces. Keep a device
                    # tensor independent of the Scheduler's output allocation.
                    self._pa_selection = (generation, model_layer.clone())
                    return (_PA, *self._pa_selection, "")
                return (
                    path,
                    generation,
                    model_layer,
                    self._trace_dual_members(a, selected),
                )
            if status not in (0, -2):
                raise RuntimeError(
                    f"CAM V2 PD {path} scheduler returned status {status}"
                )
        return None

    def receive(self, *, wait: bool) -> AFDA2FTransferPayload | None:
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
            path, generation, index, members = selection
            a = self._arenas[path]
            rank_prefix = torch.empty(
                t.world_size, device=self.device, dtype=torch.int32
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
            groups = torch.empty(
                t.expert_per_rank, device=self.device, dtype=torch.int64
            )
            if path == _PA:
                x, sf, weights, metadata = (
                    self.comm_ops.afd_async_dispatch_recv_arch35_v2(
                        *args,
                        groups,
                        t.world_size,
                        t.world_rank,
                        self.pa_rows,
                        self.dispatch_fp8,
                        CamV2SourceMode.PREFILL,
                    )
                )
                active_generation, _, phase = _control_view(
                    a["workspace"], _ACTIVE, 24, torch.int64
                ).tolist()
                if (active_generation, phase) != (generation, _MATERIALIZED):
                    raise RuntimeError(
                        f"CAM V2 PD PA DR failed to materialize generation {generation}"
                    )
                rows = int(
                    _control_view(
                        a["workspace"], _PIECE_PHYSICAL_ROWS, 4, torch.int32
                    ).item()
                )
                row_budget = self.pa_rows
            else:
                x, sf, weights, metadata = (
                    self.comm_ops.afd_async_dispatch_recv_arch35_v2(
                        *args,
                        groups,
                        t.world_size,
                        t.world_rank,
                        self.qalloc,
                        self.dispatch_fp8,
                        CamV2SourceMode.DECODE,
                    )
                )
                # DR emits aligned physical counts. The last valid end already
                # includes the padding of all preceding experts.
                last_end = int(expert_prefix[-1].item())
                rows = (last_end + EXPERT_ALIGNMENT - 1) // EXPERT_ALIGNMENT
                rows *= EXPERT_ALIGNMENT
                row_budget = self.qalloc
                if self._poll_timestamps is not None and self.da_dual_trace:
                    members = self._trace_dual_members(
                        a,
                        int(
                            _control_view(
                                a["workspace"], _ACTIVE + 8, 8, torch.int64
                            ).item()
                        ),
                    )
            self._check_owner()
            if not 0 <= rows <= row_budget:
                raise RuntimeError(
                    f"CAM V2 PD {path} returned an invalid physical row extent"
                )
            if self.device_layered:
                layer = -1
                state = CamV2Slice(
                    generation,
                    0,
                    (),
                    rank_prefix,
                    weights,
                    metadata,
                    index,
                    groups,
                    members,
                    dispatch_scale=sf[:rows] if self.dispatch_fp8 else None,
                )
            else:
                layer = self.layers[int(index.item())]
                grouped = (LayerRows(layer, 0, tuple(groups.tolist())),) if rows else ()
                state = CamV2Slice(
                    generation, 0, grouped, rank_prefix, weights, metadata
                )
            self._slice_path = path
            self.current_slice = AFDTransferContext(
                AFDTransferMetadata(layer, 0, [rows]), state
            )
            return AFDA2FTransferPayload(x[:rows], self.current_slice)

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
        t, a = self.topology, self._arenas[path]
        with torch.npu.stream(self.stream):
            weighted = result.new_empty(
                (self.pa_rows if path == _PA else self.qalloc, self.hidden)
            )
            weighted[:rows] = (result.float() * state.weights[:rows, None]).bfloat16()
            trace_sources = ""
            if self._trace_enabled and not (path == _DA and self.da_dual_enabled):
                _, mask, _ = _control_view(
                    a["workspace"], _ACTIVE, 24, torch.int64
                ).tolist()
                # offsetof(AfdFfnActive, da_source_generations) == 64 in build-30.
                source_epochs = (
                    [state.transaction] * t.attn_size
                    if path == _PA
                    else _control_view(
                        a["workspace"], _ACTIVE + 64, 32, torch.int64
                    ).tolist()
                )
                trace_sources = ",".join(
                    f"{source}:{source_epochs[source]}"
                    for source in range(t.attn_size)
                    if mask & (1 << source)
                )
            trace_final = True
            args = (
                weighted,
                state.weights,
                state.metadata,
                state.rank_prefix,
                a["buffer"],
                a["workspace"],
                a["device_context"],
                a["return_control"],
                t.world_size,
                t.world_rank,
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
                trace_final = phase == _RETIRED
                if trace_final:
                    self._pa_selection = None
            else:
                self.comm_ops.afd_async_combine_send_arch35_v2(
                    *args, CamV2SourceMode.DECODE
                )
            self.stream.synchronize()
            self._check_owner()
        if path == _DA and state.da_members and self.da_dual_trace:
            assert state.device_layer_index is not None
            cam_logger.info(
                "CAM V2 DA ffn_done rank=%d layer_slot=%d selected=%s rows=%d at_ns=%d",
                self.topology.world_rank,
                state.device_layer_index.item(),
                state.da_members,
                rows,
                monotonic_ns(),
            )
        if (
            self._trace_enabled
            and trace_final
            and not (path == _DA and self.da_dual_enabled)
        ):
            cam_logger.info(
                "CAM V2 PD trace ffn_done role=%s rank=%d sources=%s rows=%d at_ns=%d",
                path,
                t.world_rank,
                trace_sources,
                rows,
                monotonic_ns(),
            )
        self._slice_path = None
        self.current_slice = None

    def keep_serving(self, shutdown_requested: bool) -> bool:
        return self._pa_selection is not None or super().keep_serving(
            shutdown_requested
        )

    def finish_receiver(self) -> None:
        if self._pa_selection is not None:
            raise RuntimeError(
                "Outstanding PA pieces during CAM V2 PD receiver shutdown"
            )
        super().finish_receiver()

    def prepare_close(self, initialized: bool) -> None:
        if not self._owners:
            return
        if (
            self.has_pending_attention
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
            raise RuntimeError("CAM V2 PD receiver must exit before owner shutdown")
        for arena in self._da_arenas:
            arena.clear()
        self._da_arenas = ()
        for arena in self._arenas.values():
            arena.clear()
        for path in (_DA, _PA):
            owner = self._owners.get(path)
            if owner is not None:
                owner.close(self.store)
                del self._owners[path]
        self.owner = None
        if self.role_windows:
            cam_logger.info("CAM V2 PD role owners released rank=%d", t.world_rank)
        else:
            cam_logger.info("CAM V2 PD both owners released rank=%d", t.world_rank)
