# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Local Attention failure isolation on the AsyncLLM event loop."""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.engine.async_llm import AsyncLLM


# vLLM 0.34 (62d4bc3c), AsyncLLM.check_admission, unchanged signature.
# A request may have passed HTTP admission but still be tokenizing. Replace
# only the failed instance's final admission check, never the healthy path.
# Remove when upstream exposes a permanent per-frontend admission fence.
def check_admission(self, n: int = 1, request_id: str | None = None) -> None:
    # ### PATCH START: reject registration after terminal recovery failure
    from vllm.exceptions import EngineFaultedError

    raise EngineFaultedError()
    # ### PATCH END: reject registration after terminal recovery failure


def isolate_attention(frontend: AsyncLLM) -> None:
    """Fence new registrations and terminate existing collectors without an RPC."""
    # The pin registers all children synchronously after check_admission.
    # The deadline must not depend on AsyncLLM.abort sending IPC to the engine.
    frontend.check_admission = MethodType(check_admission, frontend)
    processor = frontend.output_processor
    # Parent abort removes its children as well. Snapshot the rest afterwards.
    # Native abort emits final outputs and detaches the streams from late tokens.
    if processor.parent_requests:
        processor.abort_requests(list(processor.parent_requests), internal=True)
    if processor.request_states:
        processor.abort_requests(list(processor.request_states), internal=True)
