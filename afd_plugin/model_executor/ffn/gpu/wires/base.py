# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The FFN half of an M2N wire format, as a vLLM prepare/finalize.

vLLM pairs each experts kernel with the prepare/finalize of its all2all: the
prepare step hands the kernel its rows, ids, scales and
``ExpertTokensMetadata``; the finalize step weights and reduces the kernel's
output. vLLM has one such class per all2all (DeepEP V2, NIXL EP, ...), and the
pairing rule is the class's ``activation_format``.

On an AFD FFN rank the connector has already received the rows
(``RoutedRows``) and sends the output back itself, on its own lanes and in
its own DBO order. What is left is what the rows mean to the kernel, and that
is the wire format: one subclass of ``AFDWorkerPrepareAndFinalize`` per wire.
The FFN runs each layer as vLLM's ``FusedMoEKernel`` of that class and the
layer's vLLM experts kernel.

Contract for subclasses:

- ``prepare`` reads the rows bound with ``receiving(rows)``. It ignores
  ``a1``, ``topk_ids`` and ``topk_weights``: the FFN routes nothing itself.
  It never reads vLLM's forward context; the connector's bucket ladder sizes
  the rows.
- ``finalize`` writes ``output``, the rows the connector sends back, and
  communicates nothing.
- Neither reads device values on the host: both run inside captured CUDA
  graphs.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Iterator
from contextlib import contextmanager
from typing import ClassVar

import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk

from afd_plugin.connectors.metadata import WEIGHTS_IN_FINALIZE, RoutedRows


class AFDWorkerPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular, ABC):
    """An M2N wire format's receive on the FFN, as vLLM's prepare/finalize."""

    # Name the FFN reports in the handshake (ExpertsSpec.wire).
    wire: ClassVar[str]
    # The format vLLM pairs experts kernels by
    # (FusedMoEActivationFormat.is_superset).
    FORMAT: ClassVar[mk.FusedMoEActivationFormat]
    # Where the top-k routing weights are applied. AFD's combine only sums
    # the rows it receives, so every wire applies them in finalize.
    weight_application: ClassVar[str] = WEIGHTS_IN_FINALIZE

    def __init__(self) -> None:
        super().__init__()
        self._rows: RoutedRows | None = None

    @classmethod
    def descriptor(cls) -> dict[str, str]:
        """What the FFN reports about its wire in the handshake."""
        return {
            "wire": cls.wire,
            "activation_format": cls.FORMAT.name,
            "weight_application": cls.weight_application,
        }

    @contextmanager
    def receiving(self, rows: RoutedRows) -> Iterator[None]:
        """Bind ``rows`` for the ``prepare`` called meanwhile."""
        if self._rows is not None:
            raise RuntimeError(f"{type(self).__name__} is already bound to rows")
        self._rows = rows
        try:
            yield
        finally:
            self._rows = None

    def bound_rows(self) -> RoutedRows:
        """The rows of the enclosing ``receiving``."""
        if self._rows is None:
            raise RuntimeError(
                f"{type(self).__name__}.prepare runs only inside receiving(rows)"
            )
        return self._rows

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return self.FORMAT

    def topk_indices_dtype(self) -> torch.dtype | None:
        # The FFN routes nothing; the received ids keep the transport's dtype.
        return None

    def max_num_tokens_per_rank(self) -> int | None:
        # The connector's capacity bounds the rows, not vLLM's dp metadata.
        return None

    def num_dispatchers(self) -> int:
        return 1

    def output_is_reduced(self) -> bool:
        # Each FFN rank's rows are final for its experts; Attention's combine
        # sums the FFN ranks' rows per token.
        return True


__all__ = ["AFDWorkerPrepareAndFinalize"]
