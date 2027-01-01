# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# Description: Coordinate rank setup, layer bindings and dual-slot lifetimes.
# Create: 2026-12-22
# Note: MIT covers this AsyncMega code. See the repository LICENSE.
# History: 2026-12-30 document AsyncMega source attribution.

"""Single-node 4A4F UBMEM endpoint and two independent DBO slot lifetimes."""

import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist

from .. import _C
from .options import (
    AGREEMENT_WORDS,
    OperatorOptions,
    channel_setup,
    check_agreement,
    setup_phase,
    switched_eids,
)

ATTENTION, OWNERS, SLOTS, CAPACITY, MAX_LAYERS, RECEIPT_WORDS = _C._async_dims


class MegaShape(NamedTuple):
    """Per-buffer dimensions. Defaults preserve the original standalone API."""

    hidden: int = 5120
    intermediate: int = 2304
    experts: int = 384
    top_k: int = 6


DEFAULT_SHAPE = MegaShape()
MAX_GENERATION = (1 << 32) - 1
DEFAULT_CLAMP = 10.0
SOURCE_ORDERS = ("contiguous", "interleaved")
Pair = tuple[torch.Tensor, torch.Tensor]
Layer = tuple[Pair, Pair]


def _clamp_code(value: float) -> int:
    # Mirror the endpoint's float -> BF16 conversion. Reserve zero for invalid
    # inputs, including finite floats that overflow when rounded to BF16.
    try:
        value = float(value)
        if not math.isfinite(value) or value < 0:
            return 0
        scalar = torch.tensor(
            value or 0.0, dtype=torch.float32, device="cpu"
        ).bfloat16()
    except (TypeError, ValueError, OverflowError, RuntimeError):
        return 0
    return int(scalar.view(torch.int16).item()) + 1 if scalar.isfinite().item() else 0


def profile_enabled() -> bool:
    value = os.environ.get("AFD_DG_FFN_PROFILE", "0")
    if value not in ("0", "1"):
        raise ValueError("AFD_DG_FFN_PROFILE must be 0 or 1")
    return value == "1"


def selected_transport(override: str | None) -> str:
    if override is not None:
        return override
    default = "urma" if _C._async_merge_capacity > 1 else "mte"
    return os.environ.get("AFD_DG_COMBINE_TRANSPORT", default)


class Inputs(NamedTuple):
    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor


@dataclass(frozen=True)
class Ticket:
    source: int
    slot: int
    generation: int
    layer: int
    rows: int

    @property
    def tag(self) -> int:
        return _C._async_ticket(self.generation, self.layer, self.rows)


@dataclass
class Slot:
    inputs: Inputs
    generation: int = 0
    rows: int | None = None
    pending: Ticket | None = None
    last: torch.npu.Event | None = None
    producer: int | None = None


class AsyncMegaBuffer:
    """Construct collectively, bind packed weights once and drain together.

    Ranks 0..3 serve attention. Ranks 4..7 own equal contiguous expert ranges.
    A slot has a single host producer. FFN submissions use one stream per F.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        *,
        shape: MegaShape = DEFAULT_SHAPE,
        attn_ranks_per_dp: int = 1,
        clamp: float = DEFAULT_CLAMP,
        union_store: dist.Store | None = None,
        source_order: str | None = None,
        combine_transport: str | None = None,
        dispatch_transport: str | None = None,
    ):
        if group.size() != ATTENTION + OWNERS or not 0 <= group.rank() < group.size():
            raise ValueError("Expected an ordered A0..3,F0..3 HCCL group")
        self.group = group
        self.rank = group.rank()
        self.device = torch.npu.current_device()
        # Agree before registering memory, including on invalid settings. No
        # host collective or environment lookup in Send, FFN or Recv.
        width = attn_ranks_per_dp
        self.merge_capacity = _C._async_merge_capacity
        dynamic = width == 1 and self.merge_capacity > 1
        self.merge_limit = 1
        if dynamic:
            limit = os.environ.get("AFD_DG_MERGE_LIMIT", "4")
            # Publish invalid limits as zero so every peer rejects the same
            # configuration before the first endpoint is registered.
            valid_limits = {str(n) for n in range(1, self.merge_capacity + 1)}
            self.merge_limit = int(limit) if limit in valid_limits else 0
        if source_order is None:
            default = "interleaved" if self.merge_capacity > 1 else "contiguous"
            source_order = os.environ.get("AFD_DG_SOURCE_ORDER", default)
        transport = selected_transport(combine_transport)
        # An invalid value must participate in agreement too. Raising on
        # just one rank here strands its peers in the collective or Store.
        profile = os.environ.get("AFD_DG_FFN_PROFILE", "0")
        config = [
            self.merge_capacity,
            self.merge_limit,
            _clamp_code(clamp),
            *_C._async_dims,
            _C._async_send_bucket_min_tokens,
            {"0": 1, "1": 2}.get(profile, 0),
            width if type(width) is int and width in (1, 2, 4) else 0,
            SOURCE_ORDERS.index(source_order) + 1
            if source_order in SOURCE_ORDERS
            else 0,
        ]
        # Check dimensions and derived workspace sizes before the first
        # registration. Equal rounded window sizes can hide different layouts.
        try:
            if not isinstance(shape, MegaShape) or any(
                type(n) is not int for n in shape
            ):
                raise TypeError("Expected integer MegaShape dimensions")
            layout = _C._AsyncLayout(*shape)
            config.extend((*shape, *layout.sizes))
        except (TypeError, ValueError, OverflowError):
            layout = None
            config.extend([0] * (len(MegaShape._fields) + 5))
        # Always participate, even if one rank has a bad split or rootinfo.
        # Encode faults with the same vector length as a successful setup.
        try:
            options = OperatorOptions.resolve(dispatch_transport, transport)
            if layout is not None and options.bucket:
                layout.validate_send_bucket()
            p2_eids, p1_eids = switched_eids(options, group.size())
            route_config = options.agreement(p2_eids, p1_eids)
            problem = ""
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            options = None
            problem = f" ({exc})"
            route_config = [0] * AGREEMENT_WORDS
        config.extend(route_config)
        # Collective constructions run in the same order on every rank.
        # A delayed peer gets the same ordinal without reading a stale epoch.
        if union_store is not None:
            epoch = union_store.add(f"dg/epoch/{self.rank}", 1)
            union_store = dist.PrefixStore(f"dg/{epoch}", union_store)
        self.union_store = union_store
        self._agree(
            "config",
            config,
            "clamp, model dimensions, compiled layout, AFD_DG_FFN_PROFILE, "
            "attn_ranks_per_dp (1/2/4), "
            f"AFD_DG_SOURCE_ORDER {SOURCE_ORDERS}, "
            f"AsyncMega transports, planes and kernel settings{problem}, "
            f"merge capacity and AFD_DG_MERGE_LIMIT (1..{self.merge_capacity})",
        )
        assert options is not None  # Invalid options fail collective agreement above.
        assert layout is not None
        self.shape = shape
        self.options = options
        backend = group._get_backend(torch.device("npu"))
        if union_store is None:
            name = backend.get_hccl_comm_name(self.rank)
        else:
            name = backend.get_hccl_comm_name(self.rank, init_comm=True)
            self._barrier("comm")
        self.ffn_profile = profile == "1"
        self.source_order = source_order
        self.combine_transport = transport
        self.dispatch_transport = options.dispatch
        self.attn_ranks_per_dp = width
        self.dp_size = ATTENTION // width
        self.dp_id = self.rank // width if self.rank < ATTENTION else None
        self.cp_rank = self.rank % width if self.rank < ATTENTION else None
        # Identical rootinfo does not guarantee an identical live HCCL graph.
        # Keep the selected links for registration and every Mesh pairing round.
        with setup_phase("links", self._agree):
            links = _C._AsyncLinks(
                name,
                self.rank,
                options.switched_read or options.combine == "urma",
                bool(options.mesh_readers or options.combine_mesh),
                p2_eids,
                p1_eids,
            )
        # Paired UB_MEM aliases can only be checked after mapping. Reject a
        # missing alias on every rank before starting any port exchange.
        with setup_phase("mapping", self._agree):
            self.endpoint = _C._AsyncEndpoint(
                links,
                float(clamp),
                width,
                options.dispatch_mesh or 0,
                options.paired_mte,
                layout,
            )
        self.endpoint.set_send_bucket(options.bucket)
        self.endpoint.set_early_reduce(options.early_reduce)
        self.endpoint.interleaved = source_order == "interleaved"
        if dynamic and self.rank >= ATTENTION:
            self.endpoint.set_merge_limit(self.merge_limit)
        self._init_channels()
        self.slots = (
            [Slot(Inputs(*self.endpoint.inputs(i))) for i in range(SLOTS)]
            if self.rank < ATTENTION
            else []
        )
        self.layers = 0
        self.serial = 0
        self.consumer: int | None = None
        self.closed = False
        self._close_posted = False
        torch.npu.synchronize()
        self._barrier("registered")

    def _agree(self, phase: str, values: list[int], fields: str) -> None:
        # Workspace sizes can exceed 4 GiB. Both transports carry full integers.
        size = self.group.size()
        if self.union_store is None:
            local = torch.tensor(values, dtype=torch.int64, device="npu")
            peers = torch.empty(size * len(values), dtype=torch.int64, device="npu")
            dist.all_gather_into_tensor(peers, local, group=self.group)
            agreed = peers.view(size, -1).cpu().tolist()
        else:
            self.union_store.set(f"{phase}/{self.rank}", json.dumps(values))
            agreed = [
                json.loads(self.union_store.get(f"{phase}/{i}")) for i in range(size)
            ]
        check_agreement(agreed, fields)

    def _init_channels(self) -> None:
        routes = self.options
        if routes.switched_read or routes.combine == "urma":
            with channel_setup("p2", self._exchange_ports, self._agree) as publish:
                self.endpoint.init_urma(
                    publish, routes.dispatch == "urma", routes.combine == "urma"
                )
        if routes.mesh_readers or routes.combine_mesh:
            for pair in range(ATTENTION):
                with channel_setup(
                    f"mesh/{pair}", self._exchange_ports, self._agree
                ) as publish:
                    self.endpoint.init_mesh(
                        publish, pair, routes.mesh_readers, routes.combine_mesh
                    )
        if routes.combine_p1 or routes.dispatch_p1:
            with channel_setup("p1", self._exchange_ports, self._agree) as publish:
                self.endpoint.init_p1(publish, routes.combine_p1, routes.dispatch_p1)

    def _exchange_ports(self, port: int, plane: str) -> list[int]:
        # P1, P2 and each Mesh pairing round need distinct keys in this epoch.
        size = self.group.size()
        if self.union_store is not None:
            self.union_store.set(f"dg/urma/{plane}/{self.rank}", str(port))
            return [
                int(self.union_store.get(f"dg/urma/{plane}/{i}")) for i in range(size)
            ]
        local = torch.tensor([port], dtype=torch.int32, device="npu")
        ports = torch.empty(size, dtype=torch.int32, device="npu")
        dist.all_gather_into_tensor(ports, local, group=self.group)
        return ports.cpu().tolist()

    def _barrier(self, phase: str) -> None:
        if self.union_store is None:
            dist.barrier(group=self.group)
            return
        keys = [f"dg/{phase}/{i}" for i in range(self.group.size())]
        self.union_store.set(keys[self.rank], "1")
        self.union_store.wait(keys)

    def dp_members(self, dp: int) -> tuple[int, ...]:
        """Physical A ranks for an FFN logical queue's DP."""
        if not 0 <= dp < self.dp_size:
            raise ValueError("Invalid attention DP")
        start = dp * self.attn_ranks_per_dp
        return tuple(range(start, start + self.attn_ranks_per_dp))

    def bind_weights(self, layers: Sequence[Layer]) -> None:
        """Collectively bind the same number of shared (A) and routed (F) layers."""
        if self.closed or self.layers:
            raise ValueError("Bind once on an open buffer")
        count = len(layers)
        self._agree("layers", [count if 1 <= count <= MAX_LAYERS else 0], "layer count")
        with setup_phase("weights", self._agree):
            self.endpoint.bind(list(layers))
            torch.npu.synchronize()
        self.layers = count

    def check_active(self) -> None:
        if self.closed or not self.layers or self.device != torch.npu.current_device():
            raise RuntimeError("Closed, unbound or incorrect current NPU")
        if _C.get_dry_run():
            raise RuntimeError("Use precompile_async for compile-only operation")

    def attention_slot(self, index: int) -> Slot:
        self.check_active()
        if self._close_posted:
            raise RuntimeError("Attention has already signalled close")
        if not 0 <= index < len(self.slots):
            raise ValueError("Expected attention rank and slot 0 or 1")
        return self.slots[index]

    def acquire(self, slot: int, rows: int) -> Inputs:
        """Return a writable FP8 snapshot. Fill and publish on the current stream."""
        state = self.attention_slot(slot)
        if not 0 <= rows <= CAPACITY:
            raise ValueError("Expected a CP shard within the registered row capacity")
        if state.rows is not None or state.generation >= MAX_GENERATION:
            raise RuntimeError("Slot busy or generation exhausted")
        stream = torch.npu.current_stream()
        if state.last is not None:
            stream.wait_event(state.last)
        state.rows = rows
        state.producer = stream.npu_stream
        return Inputs(*(tensor[:rows] for tensor in state.inputs))

    def signal_attention_close(self) -> None:
        """Wake queued FFN claims after both slots' last Recvs. Keep the window."""
        self.check_active()
        if self.rank >= ATTENTION:
            raise RuntimeError("Only Attention can signal close")
        if self._close_posted:
            return
        if any(s.rows is not None for s in self.slots):
            raise RuntimeError("Drain all outstanding tickets before shutdown")
        stream = torch.npu.current_stream()
        for slot in self.slots:
            if slot.last is not None:
                stream.wait_event(slot.last)
        self.endpoint.send(0, 0)
        self._close_posted = True

    def finish(self) -> None:
        """Release resources collectively, also supporting standalone operators."""
        if self.rank < ATTENTION:
            self.signal_attention_close()
        else:
            self.check_active()
        # Only a successful device sync and peer barrier permit reuse of
        # the registered segment and its URMA channels.
        self.closed = True
        torch.npu.synchronize()
        self._barrier("finished")
        self.endpoint.release_after_drain()
