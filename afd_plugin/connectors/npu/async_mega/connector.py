# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A5 eager Mega communication and fused expert backend."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from afd_plugin.connectors.base import AFDConnectorBase, ConnectorExtraInfo
from afd_plugin.distributed.afd_process_group import (
    DefaultProcessGroupSwitcher,
    init_afd_process_group,
)
from afd_plugin.validation import is_v41_mega_attention

from .mega_runtime import atten_send
from .mega_startup import agree_layer_selection
from .mega_weights import pack_layer_weights

if TYPE_CHECKING:
    from torch_npu.npu import Event, Stream
    from vllm.config import VllmConfig

    from afd_plugin.config import AFDConfig
    from afd_plugin.connectors import AFDA2FTransferPayload
    from afd_plugin.connectors.metadata import AFDTransferContext

    from .mega_layers import LayerWeights, MegaModelSpec
    from .ops import AsyncMegaBuffer, Ticket
    from .ops.mega.async_mega import Inputs

STARTUP_TIMEOUT = timedelta(minutes=30)
POLL_SECONDS = 0.001
FFN_SUBMISSION_DEPTH = 8
FFN_QUEUE_POLL_SECONDS = 0.0001
# A submitted operator may still wait for work on device. Shutdown must
# give up with an explicit error instead of destroying a live ubatch window.
CLOSE_LOCK_TIMEOUT_SECONDS = 5.0
CLOSE_DEVICE_TIMEOUT_SECONDS = 5.0
CLOSE_PEER_TIMEOUT_SECONDS = 5.0
# Allow Attention to finish asynchronous decode and native worker cleanup while
# the FFN loop can still answer requests. This precedes the local close budgets.
ATTENTION_DRAIN_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class MegaExtraInfo(ConnectorExtraInfo):
    attn_ranks_per_dp: int | None = None

    def to_mapping(self) -> dict[str, int]:
        if self.attn_ranks_per_dp is None:
            return {}
        return {"attn_ranks_per_dp": self.attn_ranks_per_dp}


@dataclass
class MegaLane:
    """One ordered FFN submission stream for both independent Attention slots."""

    group: dist.ProcessGroup
    buffer: AsyncMegaBuffer
    stream: Stream | None = None
    completions: deque[Event] = field(default_factory=deque)
    drain_failed: bool = False


def validate_mega_config(
    config: VllmConfig, afd: AFDConfig, model: MegaModelSpec
) -> None:
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    if (
        get_ascend_device_type() != AscendDeviceType.A5
        or config.model_config.dtype != torch.bfloat16
    ):
        raise ValueError("Mega requires A5 with BF16 input")
    attn, ffn = afd.num_attention_ranks, afd.num_ffn_ranks
    if (attn, ffn) != (4, 4) or model.num_experts != 384:
        raise ValueError("AsyncMega requires DeepSeek-V4.1 Flash on one 4A4F node")
    p = config.parallel_config
    if (
        p.tensor_parallel_size != 1
        or p.data_parallel_size * p.prefill_context_parallel_size
        != (attn if afd.role == "attention" else ffn)
        or (
            p.pipeline_parallel_size,
            p.decode_context_parallel_size,
        )
        != (1, 1)
        or (
            p.prefill_context_parallel_size != 1
            and not is_v41_mega_attention(config, afd)
        )
        or (
            afd.role == "ffn"
            and (not p.enable_expert_parallel or p.use_sequence_parallel_moe)
        )
        or p.expert_placement_strategy != "linear"
        or p.enable_eplb
        or p.enable_elastic_ep
        or p.eplb_config.num_redundant_experts
    ):
        raise ValueError(
            "Mega requires role DP * TP * PCP equal to its rank count, PP/DCP=1, "
            "TP1 and static FFN EP without SP"
        )
    if (p.enable_dbo or p.use_ubatching) and (
        afd.role != "attention" or p.num_ubatches != 2
    ):
        raise ValueError(
            "Mega DBO requires two Attention ubatches and an unbatched FFN"
        )
    if (
        not config.model_config.enforce_eager
        or config.speculative_config is not None
        or not afd.compute_gate_on_attention
        or not afd.async_dp
    ):
        raise ValueError(
            "Mega requires eager ModelRunnerV2, async DP, Attention routing"
        )


class CAMAsyncMegaAFDConnector(AFDConnectorBase):
    extra_info: MegaExtraInfo

    @classmethod
    def parse_extra_config(cls, raw: Mapping[str, Any] | None) -> MegaExtraInfo:
        # Match the base interface: values are unvalidated here and may have
        # any type. Validate them before constructing the typed MegaExtraInfo.
        raw = raw or {}
        if set(raw) - {"attn_ranks_per_dp"}:
            raise ValueError("Unknown Mega connector_extra_config field")
        width = raw.get("attn_ranks_per_dp")
        if "attn_ranks_per_dp" in raw and (type(width) is not int or width < 1):
            raise ValueError("attn_ranks_per_dp must be a positive integer")
        return MegaExtraInfo(width)

    def __init__(
        self,
        rank: int,
        local_rank: int,
        vllm_config: VllmConfig,
        afd_config: AFDConfig,
        role_rank: int,
    ) -> None:
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (
            get_mega_model_spec,
        )

        self.model_spec = get_mega_model_spec(vllm_config)
        self.attn_size = afd_config.num_attention_ranks
        self.ffn_size = afd_config.num_ffn_ranks
        self.world_rank = (
            role_rank if afd_config.role == "attention" else self.attn_size + role_rank
        )
        self.lane: MegaLane | None = None
        self.num_ubatches = 1
        self.ubatch_tickets: list[Ticket | None] = []
        self._recv_locks: list[threading.Lock] = []
        self.layer_ids: list[int] = []
        self.layered_weights: list[LayerWeights] = []
        self.layer_slots: dict[int, int] = {}
        # Each rank submits either Attention sends or FFN claims. Serialize
        # those submissions with close while keeping Recv independent.
        self._step_lock = threading.Lock()
        self._closed = False
        self._shutdown_store: dist.Store | None = None

    @property
    def is_initialized(self) -> bool:
        return self.lane is not None

    def prepare_layers(self, weights: Mapping[int, LayerWeights]) -> None:
        """Accept model-extracted, Mega-formatted tensors indexed by layer ID."""
        self.layered_weights = pack_layer_weights(weights)
        self.layer_ids = sorted(weights)

    def init_afd_connector(self, *, preparation_error: Exception | None = None) -> None:
        if self.is_initialized:
            return
        self._closed = False
        stores: list[dist.Store] = []
        attention = self.afd_config.role == "attention"

        def initialize_startup(store: dist.Store) -> None:
            self._shutdown_store = dist.PrefixStore("shutdown", store)
            # FFN TP can differ from Attention TP. Share actual widths and check
            # all explicit declarations before anyone enters buffer collectives.
            parallel = self.vllm_config.parallel_config
            width = (
                parallel.tensor_parallel_size * parallel.prefill_context_parallel_size
                if attention
                else 0
            )
            dbo = attention and (parallel.enable_dbo or parallel.use_ubatching)
            store.set(
                f"tp/{self.world_rank}",
                f"{width} {self.extra_info.attn_ranks_per_dp or 0} {int(dbo)}",
            )
            widths = [
                tuple(map(int, store.get(f"tp/{i}").split()))
                for i in range(self.attn_size + self.ffn_size)
            ]
            self.attn_ranks_per_dp = widths[0][0]
            if (
                self.attn_size % self.attn_ranks_per_dp
                or any(
                    actual != self.attn_ranks_per_dp
                    for actual, _, _ in widths[: self.attn_size]
                )
                or any(
                    declared not in (0, self.attn_ranks_per_dp)
                    for _, declared, _ in widths
                )
            ):
                raise ValueError("Inconsistent Attention TP * PCP / attn_ranks_per_dp")
            use_ubatching = widths[0][2]
            if any(dbo != use_ubatching for _, _, dbo in widths[: self.attn_size]):
                raise ValueError("All Attention ranks must agree on Mega ubatching")
            self.num_ubatches = 1 + int(use_ubatching)
            # Each Attention rank reports its largest possible single-slot dispatch.
            if attention:
                scheduler = self.vllm_config.scheduler_config
                parent = scheduler.max_num_batched_tokens
                rows = parent
                if dbo:
                    # MRV2 keeps batches below the threshold unsplit. Without
                    # speculative decoding each decode request adds one row.
                    prefill = min(parent, parallel.dbo_prefill_token_threshold - 1)
                    decode = min(
                        parent,
                        scheduler.max_num_seqs,
                        parallel.dbo_decode_token_threshold - 1,
                    )
                    rows = max((parent + 1) // 2, prefill, decode)
                store.set(f"capacity/{self.role_rank}", str(rows))
            self.capacity = max(
                int(store.get(f"capacity/{i}")) for i in range(self.attn_size)
            )
            # Weight conversion may already have failed loading the extension.
            # Report the first error from each rank before entering HCCL.
            error = preparation_error
            if error is None:
                try:
                    from . import ops
                    from .ops.mega.async_mega import CAPACITY

                    if self.capacity > CAPACITY:
                        raise ValueError(
                            f"AsyncMega slot needs {self.capacity} rows, "
                            f"built for {CAPACITY}"
                        )
                    ops.precompile_async(
                        arch=ops.get_npu_arch(),
                        attn_ranks_per_dp=self.attn_ranks_per_dp,
                    )
                    self.ops = ops
                except Exception as exc:
                    error = exc
            self.layer_slots = agree_layer_selection(
                store,
                self.attn_size,
                self.ffn_size,
                self.world_rank,
                self.layer_ids,
                timeout=STARTUP_TIMEOUT,
                preparation_error=error,
            )
            store.set_timeout(STARTUP_TIMEOUT)
            stores.append(store)

        group = init_afd_process_group(
            backend="hccl",
            init_method=f"tcp://{self.afd_config.host}:{self.afd_config.port}",
            world_size=self.attn_size + self.ffn_size,
            rank=self.world_rank,
            group_name="afd_mega",
            timeout=STARTUP_TIMEOUT,
            store_callback=initialize_startup,
        )
        try:
            store = stores[0]
            with DefaultProcessGroupSwitcher(dist.group.WORLD, group):
                buffer = self.ops.AsyncMegaBuffer(
                    group,
                    attn_ranks_per_dp=self.attn_ranks_per_dp,
                    clamp=self.model_spec.activation_parameters[0],
                    union_store=store,
                )
                buffer.bind_weights(self.layered_weights)
            lane = MegaLane(group, buffer)
            self.lane = lane
            self.ubatch_tickets = [None] * self.num_ubatches
            self._recv_locks = [threading.Lock() for _ in range(self.num_ubatches)]
            if not attention:
                lane.stream = torch.npu.Stream()
                lane.stream.wait_stream(torch.npu.current_stream())
        except Exception:
            # An incomplete collective must never return a window to the pool.
            self.lane = None
            dist.destroy_process_group(group)
            raise

    @contextmanager
    def direct_send(self, stage: int, layer: int, rows: int) -> Iterator[Inputs]:
        """Borrow one DBO slot on the producer stream and publish after both writers."""
        if not 0 <= stage < self.num_ubatches:
            raise RuntimeError("Unexpected Mega Attention ubatch")
        with self._step_lock:
            if self._closed or self.lane is None:
                raise RuntimeError("Mega connector is unavailable")
            if self.ubatch_tickets[stage] is not None:
                raise RuntimeError("Mega receive is pending for this stage")
            buffer = self.lane.buffer
            layer_slot = self.layer_slots[layer]
            # acquire orders all writes after the previous Recv of this slot.
            inputs = buffer.acquire(stage, rows)
            try:
                yield inputs
            except BaseException:
                # Do not publish a partially produced batch or reuse its storage
                # on a different stream before the submitted writes retire.
                state = buffer.attention_slot(stage)
                state.last = torch.npu.current_stream().record_event()
                state.rows = state.producer = None
                raise
            self.ubatch_tickets[stage] = self.ops.async_attn_send(
                buffer, stage, layer_slot
            )

    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: torch.Tensor,
    ) -> None:
        stage = context.metadata.stage_idx
        if not 0 <= stage < self.num_ubatches:
            raise RuntimeError("Unexpected Mega Attention ubatch")
        with self._step_lock:
            if self._closed:
                raise RuntimeError("Cannot send on a closed Mega connector")
            lane = self.lane
            assert lane is not None
            if self.ubatch_tickets[stage] is not None:
                raise RuntimeError(
                    "Mega eager supports one outstanding ticket per ubatch"
                )
            # Do not run the other ubatch's receive here. Its result remains in
            # its own slot until the owner resumes after dbo_yield().
            ticket = atten_send(
                hidden_states,
                kwargs["topk_ids"],
                kwargs["topk_weights"],
                lane.buffer,
                stage,
                self.layer_slots[context.metadata.layer_idx],
            )
            self.ubatch_tickets[stage] = ticket

    def recv_ffn_output(
        self, ref_tensor: torch.Tensor | None = None, ubatch_idx: int = 0, **kwargs
    ) -> torch.Tensor:
        if not 0 <= ubatch_idx < self.num_ubatches:
            raise RuntimeError("Unexpected Mega Attention ubatch")
        with self._recv_locks[ubatch_idx]:
            ticket = self.ubatch_tickets[ubatch_idx]
            if ticket is None:
                raise RuntimeError("Mega combine requires the matching ubatch ticket")
            assert self.lane is not None
            output = self.ops.async_attn_recv(self.lane.buffer, ticket)
            self.ubatch_tickets[ubatch_idx] = None
            return output

    def execute_next_experts(self) -> None:
        with self._step_lock:
            if self._closed:
                return
            lane = self.lane
            assert lane is not None
            # In stream order, the oldest event frees the next submission slot.
            full = len(lane.completions) == FFN_SUBMISSION_DEPTH
            if not full or lane.completions[0].query():
                if lane.stream is None:
                    self.ops.async_mega_ffn(lane.buffer)
                    torch.npu.synchronize()
                else:
                    with torch.npu.stream(lane.stream):
                        self.ops.async_mega_ffn(lane.buffer)
                        completion = (
                            lane.completions.popleft() if full else torch.npu.Event()
                        )
                        completion.record(lane.stream)
                        lane.completions.append(completion)
                return
        time.sleep(FFN_QUEUE_POLL_SECONDS)

    def recv_attn_output(
        self, ubatch_idx: int = 0, **kwargs: Any
    ) -> AFDA2FTransferPayload:
        raise RuntimeError(
            "Mega FFN runs recv, compute and send in execute_next_experts"
        )

    def send_ffn_output(
        self, ffn_output: torch.Tensor, context: AFDTransferContext, **kwargs: Any
    ) -> None:
        raise RuntimeError("Mega FFN sends results inside fused_moe")

    def stop_after_attention(self) -> None:
        """Keep serving until no Attention rank can publish more work."""
        lane = self.lane
        assert lane is not None
        # EngineCore and the worker can both request shutdown. A failed wait
        # must not restart its budget or let a late peer release the window.
        if lane.drain_failed:
            raise RuntimeError("Mega Attention did not drain; retain resources")
        store = self._shutdown_store
        if store is None:
            raise RuntimeError("Mega shutdown store is unavailable; retain resources")
        try:
            store.wait(
                [f"drained/{rank}" for rank in range(self.attn_size)],
                timedelta(seconds=ATTENTION_DRAIN_TIMEOUT_SECONDS),
            )
        except (RuntimeError, TimeoutError, OSError) as exc:
            lane.drain_failed = True
            raise RuntimeError(
                "Mega Attention did not drain; retain resources"
            ) from exc
        # All producers have now signalled the device. Queued claims can
        # retire immediately, including those posted before the daemon stops.

    def close(self) -> None:
        # Wait for an in-flight step and block later ones: this connector is
        # closed by the worker while the FFN loop may still be submitting.
        if not self._step_lock.acquire(timeout=CLOSE_LOCK_TIMEOUT_SECONDS):
            raise RuntimeError(
                "Mega FFN step did not return; retain resources until it exits"
            )
        try:
            self._closed = True
            if self.lane is not None:
                if any(ticket is not None for ticket in self.ubatch_tickets):
                    raise RuntimeError("Mega receive is pending; retain resources")
                if self.world_rank < self.attn_size:
                    # Order the close signal after both Recvs. The stream
                    # marker below fences it before publishing drained/<rank>.
                    self.lane.buffer.signal_attention_close()
                self._wait_device_idle()
                self._wait_peer_drain()
                self.lane.buffer.finish()
                dist.destroy_process_group(self.lane.group)
                self.lane = None
            self.layer_ids.clear()
            self.layered_weights.clear()
            self.layer_slots.clear()
        finally:
            self._step_lock.release()

    def _wait_peer_drain(self) -> None:
        """Publish local quiescence, then bound peer acknowledgement on the host."""
        store = self._shutdown_store
        if store is None:
            raise RuntimeError("Mega shutdown store is unavailable; retain resources")
        deadline = time.monotonic() + CLOSE_PEER_TIMEOUT_SECONDS
        if self.world_rank < self.attn_size:
            # Early Attention ranks also wait for the slowest producer and
            # the FFN loop and stream to drain before FFN can acknowledge.
            deadline += (
                ATTENTION_DRAIN_TIMEOUT_SECONDS
                + CLOSE_LOCK_TIMEOUT_SECONDS
                + CLOSE_DEVICE_TIMEOUT_SECONDS
            )
        try:
            # Bound set() too: the Store server itself may have exited. This
            # connector owns the prefix and uses it only during shutdown.
            store.set_timeout(timedelta(seconds=CLOSE_PEER_TIMEOUT_SECONDS))
            store.set(f"drained/{self.world_rank}", "1")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Mega shutdown publication exceeded its deadline")
            store.wait(
                [f"drained/{rank}" for rank in range(self.attn_size + self.ffn_size)],
                timedelta(seconds=remaining),
            )
        except (RuntimeError, TimeoutError, OSError) as exc:
            raise RuntimeError(
                "Mega peers did not confirm shutdown; retain resources"
            ) from exc
        # Retain the Store reference after success so this rank does not drop
        # the rendezvous server while peers are still reading acknowledgements.

    def _wait_device_idle(self) -> None:
        """Wait for submitted work with a deadline; keep the windows on timeout."""
        pending = []
        if self.lane is not None and self.lane.stream is not None:
            # A marker at the tail covers every submitted FFN call.
            pending.append(self.lane.stream.record_event())
        current = torch.npu.Event()
        current.record()
        pending.append(current)
        deadline = time.monotonic() + CLOSE_DEVICE_TIMEOUT_SECONDS
        while not all(event.query() for event in pending):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Mega FFN device work did not stop; retain resources"
                )
            time.sleep(POLL_SECONDS)
