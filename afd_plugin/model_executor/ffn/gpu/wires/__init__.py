# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""M2N wire formats on the FFN, one vLLM prepare/finalize class each.

Each MoE layer reads the rows as the wire its experts kernel pairs with
(``routed_experts._wire_for``).
"""

from __future__ import annotations

from afd_plugin.model_executor.ffn.gpu.wires.base import AFDWorkerPrepareAndFinalize
from afd_plugin.model_executor.ffn.gpu.wires.deep_v2 import (
    DeepEPV2WorkerPrepareAndFinalize,
)
from afd_plugin.model_executor.ffn.gpu.wires.standard import (
    StandardWorkerPrepareAndFinalize,
)

__all__ = [
    "AFDWorkerPrepareAndFinalize",
    "DeepEPV2WorkerPrepareAndFinalize",
    "StandardWorkerPrepareAndFinalize",
]
