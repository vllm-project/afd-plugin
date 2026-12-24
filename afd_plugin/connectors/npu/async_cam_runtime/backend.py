# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Transport selection and work contracts for async CAM sessions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from afd_plugin.connectors.base import FFNExecutionSession

if TYPE_CHECKING:
    import torch
    from torch import Tensor

    from afd_plugin.connectors.metadata import AFDA2FTransferPayload, AFDTransferContext
    from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layout import (
        CAMDispatchLayout,
    )
    from afd_plugin.connectors.npu.async_cam_runtime.transaction_layout import LayerRows


class CAMBackend(Enum):
    PUSH = "push"
    PULL = "pull"
    REGISTERED_BUFFER = "registered_buffer"


def select_cam_backend(*, pull: bool) -> CAMBackend:
    # Admission may run before torch-npu loads. Both stages use the same selector.
    from afd_plugin.compat.npu.ops import uses_afd_async_registered_buffers

    if uses_afd_async_registered_buffers():
        return CAMBackend.REGISTERED_BUFFER
    return CAMBackend.PULL if pull else CAMBackend.PUSH


@dataclass(frozen=True, slots=True)
class RegisteredExpertBatch:
    context: AFDTransferContext
    hidden_states: Tensor
    groups: tuple[LayerRows, ...]
    output: Tensor | None


class RegisteredFFNWork(Protocol):
    def poll_experts(self) -> RegisteredExpertBatch | None: ...


@dataclass(frozen=True, slots=True)
class DispatchLimits:
    """Bound source geometry. A window remains owned until its return is ordered."""

    window_count: int
    max_inflight: int
    max_tokens_per_dispatch: int
    max_tokens_per_round: int

    def __post_init__(self) -> None:
        if not 1 <= self.max_inflight <= self.window_count:
            raise ValueError("In-flight capacity must fit the registered windows")
        if min(self.max_tokens_per_dispatch, self.max_tokens_per_round) < 1:
            raise ValueError("Dispatch and round capacities must be positive")

    @property
    def supports_concurrent_dispatch(self) -> bool:
        return self.max_inflight > 1


class CAMSession(FFNExecutionSession, ABC):
    """Common lifecycle; registered-buffer sessions also supply nonblocking work."""

    # Legacy compact transports and V1 serialize through the receive hook.
    dispatch_limits: DispatchLimits | None = None
    supports_megaffn_service = False
    persistent_pd = False
    shares_scheduler_batch_limit = True

    @property
    @abstractmethod
    def topk_dtype(self) -> torch.dtype: ...

    @abstractmethod
    def send_attention(
        self,
        connector: CAMAsyncAFDConnector,
        context: AFDTransferContext,
        hidden_states: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
        layout: CAMDispatchLayout | None,
    ) -> None: ...

    @abstractmethod
    def combine_attention(
        self,
        connector: CAMAsyncAFDConnector,
        ref_tensor: Tensor,
        ubatch_idx: int,
        context: AFDTransferContext | None,
    ) -> Tensor: ...

    @abstractmethod
    def receive_ffn(
        self, connector: CAMAsyncAFDConnector, ubatch_idx: int, **kwargs: Any
    ) -> AFDA2FTransferPayload: ...

    @abstractmethod
    def return_ffn(
        self,
        connector: CAMAsyncAFDConnector,
        ffn_output: Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None: ...

    @property
    def registered_work(self) -> RegisteredFFNWork | None:
        return None

    def allocation_signature(self, hccl_mib: str) -> tuple[int | str, ...]:
        return ()

    def await_registration(self, timeout_seconds: int) -> None:
        """Wait for remote windows when required by the backend."""
