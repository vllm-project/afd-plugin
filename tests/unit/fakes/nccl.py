# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""In-process loopback for the M2N NCCL transport's ``PeerExchange``.

A send copies its tensor into the (source, destination) mailbox; a receive
takes that pair's oldest message, which must match its shape and dtype, as
NCCL matches point-to-point transfers in order. Tests run every sender before
its receivers.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence

import torch

Transfer = tuple[torch.Tensor, int]


class LoopbackNetwork:
    """Mailboxes of one communicator's ranks."""

    def __init__(self) -> None:
        self.mailboxes: dict[tuple[int, int], deque[torch.Tensor]] = defaultdict(deque)
        # (source, destination, rows) of every send, in order.
        self.sent: list[tuple[int, int, int]] = []

    def exchange(self, rank: int) -> LoopbackExchange:
        return LoopbackExchange(self, rank)

    def pending(self) -> int:
        """Messages sent but not received."""
        return sum(len(queue) for queue in self.mailboxes.values())


class LoopbackExchange:
    """One rank's ``PeerExchange`` on a ``LoopbackNetwork``."""

    def __init__(self, network: LoopbackNetwork, rank: int) -> None:
        self.network = network
        self.rank = rank
        self.closed = False

    def exchange(self, sends: Sequence[Transfer], recvs: Sequence[Transfer]) -> None:
        for tensor, peer in sends:
            if not tensor.is_contiguous():
                raise ValueError("NCCL sends contiguous tensors only")
            self.network.mailboxes[(self.rank, peer)].append(tensor.clone())
            self.network.sent.append((self.rank, peer, tensor.shape[0]))
        for tensor, peer in recvs:
            queue = self.network.mailboxes[(peer, self.rank)]
            if not queue:
                raise RuntimeError(f"rank {self.rank} receives from {peer}: no message")
            message = queue.popleft()
            if message.shape != tensor.shape or message.dtype != tensor.dtype:
                raise RuntimeError(
                    f"rank {self.rank} receives {tuple(tensor.shape)} "
                    f"{tensor.dtype} from {peer}, which sent "
                    f"{tuple(message.shape)} {message.dtype}"
                )
            tensor.copy_(message)

    def close(self) -> None:
        self.closed = True
