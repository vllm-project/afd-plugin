# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Prompt-tail decode execution helpers for pinned vLLM-Ascend 7dcdb690."""

from __future__ import annotations

from copy import copy
from dataclasses import is_dataclass, replace
from typing import Any

import numpy as np


def effective_prefill_mask(batch: Any, num_reqs: int) -> np.ndarray:
    """Return the prefill mask after applying vLLM's prompt-tail decode rule.

    A request with ``is_prefilling_np=True`` and ``prefill_runs_as_decode_np=True``
    is a one-token prompt tail that vLLM admitted to the decode graph. Downstream
    V4.1 attention/replay/Engram metadata must observe ``False`` for that row
    without mutating the original request classification on ``batch``.
    """
    is_prefilling = batch.is_prefilling_np[:num_reqs]
    runs_as_decode = getattr(batch, "prefill_runs_as_decode_np", None)
    if runs_as_decode is None:
        return is_prefilling
    runs_as_decode = runs_as_decode[:num_reqs]
    if runs_as_decode.shape != is_prefilling.shape:
        raise RuntimeError(
            "prefill_runs_as_decode_np and is_prefilling_np must cover the "
            f"same request rows: got {runs_as_decode.shape} and "
            f"{is_prefilling.shape}"
        )
    return is_prefilling & ~runs_as_decode


def batch_with_effective_prefill(
    batch: Any,
    *,
    num_reqs_padded: int | None = None,
) -> Any:
    """Return a shallow copy with decode-shaped prompt-tail and padded slots.

    The caller's ``batch`` is never mutated so scheduler, KV cache, and other
    components continue to see the original request flags.
    """
    num_reqs = int(batch.num_reqs)
    raw = batch.is_prefilling_np
    effective = effective_prefill_mask(batch, num_reqs)
    padded_len = (
        int(num_reqs_padded)
        if num_reqs_padded is not None
        else max(int(raw.shape[0]), num_reqs)
    )
    runs_as_decode = getattr(batch, "prefill_runs_as_decode_np", None)
    has_effective_prefill = bool(effective.any())
    unchanged = (
        padded_len == int(raw.shape[0])
        and runs_as_decode is None
        and np.array_equal(effective, raw[:num_reqs])
    )
    if unchanged:
        return batch
    padded_mask = np.zeros(padded_len, dtype=np.bool_)
    padded_mask[:num_reqs] = effective
    updates: dict[str, Any] = {"is_prefilling_np": padded_mask}
    if hasattr(batch, "prefill_runs_as_decode_np"):
        updates["prefill_runs_as_decode_np"] = None
    if hasattr(batch, "has_prefill"):
        updates["has_prefill"] = has_effective_prefill
    if hasattr(batch, "decode_graph_eligible"):
        updates["decode_graph_eligible"] = not has_effective_prefill
    if is_dataclass(batch) and not isinstance(batch, type):
        return replace(batch, **updates)
    copied = copy(batch)
    for name, value in updates.items():
        setattr(copied, name, value)
    return copied
