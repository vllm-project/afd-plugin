# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""vLLM's Standard contract on the FFN: the ``standard`` wire.

``Standard``-format experts kernels (Marlin, CUTLASS, FlashInfer CUTLASS) are
not specified for ``-1`` ids or padding rows; vLLM pairs them with
``Standard`` all2alls, whose receive hands every row a valid expert id.
vLLM's DeepEP high-throughput receive (``DeepEPHTPrepareAndFinalize``) does
so by pointing each inactive route at an expert the expert map sends to
``-1``.

``StandardWorkerPrepareAndFinalize`` reads the same received rows as the
``deepep_v2`` wire, with that rule and no host read: inactive routes and
padding rows become a sentinel expert ``E`` (one past the layer's experts),
which one extra entry of the layer's expert map sends to ``-1``. The kernel
then skips them as it skips any expert held elsewhere.
"""

from __future__ import annotations

import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk

from afd_plugin.connectors.metadata import STANDARD_WIRE
from afd_plugin.model_executor.ffn.gpu.wires.deep_v2 import (
    DeepEPV2WorkerPrepareAndFinalize,
)


class StandardWorkerPrepareAndFinalize(DeepEPV2WorkerPrepareAndFinalize):
    """vLLM's Standard contract on rows the connector already received."""

    wire = STANDARD_WIRE
    FORMAT = mk.FusedMoEActivationFormat.Standard

    @property
    def inactive_id(self) -> int:
        """The sentinel expert ``E``; ``kernel_expert_space`` maps it to
        ``-1``."""
        return self.num_experts

    def kernel_expert_space(
        self, expert_map: torch.Tensor | None
    ) -> tuple[int, torch.Tensor | None]:
        """``E + 1`` experts and the layer's expert map (every expert local
        without EP) with the sentinel's entry, ``-1``, appended."""
        if expert_map is None:
            expert_map = torch.arange(self.num_experts, dtype=torch.int32)
        sentinel = expert_map.new_full((1,), -1)
        return self.num_experts + 1, torch.cat((expert_map, sentinel))


__all__ = ["StandardWorkerPrepareAndFinalize"]
