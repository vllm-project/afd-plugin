# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""M2N wire formats on the FFN, one vLLM prepare/finalize class each.

``WIRES`` maps the name the FFN reports in the handshake
(``ExpertsSpec.wire``) to its class, as ``TRANSPORTS`` does for the
connector's transports. A new wire is a new ``AFDWorkerPrepareAndFinalize``
subclass registered here; the FFN's experts driver needs no change.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from afd_plugin.model_executor.ffn.gpu.wires.base import AFDWorkerPrepareAndFinalize
from afd_plugin.model_executor.ffn.gpu.wires.deep_v2 import (
    DeepEPV2WorkerPrepareAndFinalize,
)

WIRES: Final[Mapping[str, type[AFDWorkerPrepareAndFinalize]]] = {
    DeepEPV2WorkerPrepareAndFinalize.wire: DeepEPV2WorkerPrepareAndFinalize,
}

__all__ = [
    "WIRES",
    "AFDWorkerPrepareAndFinalize",
    "DeepEPV2WorkerPrepareAndFinalize",
]
