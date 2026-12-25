# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Model-provided FFN invocation plan for the synchronous FFN runner.

Most model families execute one FFN call per physical MoE layer and keep the
old index-based runner fallback.  A model whose execution order differs from
its parameter inventory (for example a looped model with shared weights) owns
a plan and exposes it through ``get_ffn_execution_plan()``.  Each call carries
the logical identity used on the wire and the module identity used to select
the weight owner and forward-context MoE index.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class FfnExecutionCall:
    """One FFN invocation in wire order."""

    logical_layer_idx: int
    moe_layer_idx: int


def _validate_calls(calls: Iterable[FfnExecutionCall]) -> tuple[FfnExecutionCall, ...]:
    resolved = tuple(calls)
    for call in resolved:
        if not isinstance(call, FfnExecutionCall):
            raise TypeError(
                "get_ffn_execution_plan() must return FfnExecutionCall entries"
            )
        if call.logical_layer_idx < 0 or call.moe_layer_idx < 0:
            raise ValueError("FFN execution plan indices must be non-negative")
    return resolved


def resolve_ffn_execution_plan(
    model: object,
) -> tuple[FfnExecutionCall, ...] | None:
    """Return a model's explicit FFN plan, or ``None`` for the legacy fallback.

    Models that do not provide the hook keep the existing physical-layer loop.
    A model that provides the hook must return either ``None`` or a complete,
    ordered sequence; an empty list is rejected because it would silently skip
    every FFN transaction.
    """

    get_plan = getattr(model, "get_ffn_execution_plan", None)
    if not callable(get_plan):
        return None
    plan = get_plan()
    if plan is None:
        return None
    calls = _validate_calls(plan)
    if not calls:
        raise ValueError("get_ffn_execution_plan() must not be empty")
    return calls


__all__: Final[tuple[str, ...]] = (
    "FfnExecutionCall",
    "resolve_ffn_execution_plan",
)
