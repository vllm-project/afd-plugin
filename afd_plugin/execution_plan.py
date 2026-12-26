# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Execution plan normalization for AFD microbatches and scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class BatchPartition(str, Enum):
    WHOLE_BATCH = "whole_batch"
    MICROBATCH = "microbatch"


class SchedulingPolicy(str, Enum):
    SERIAL = "serial"
    DBO = "dbo"


class ExecutionBackend(str, Enum):
    EAGER = "eager"
    GRAPH = "graph"


# Native vLLM graph modes that map to the internal GRAPH backend.
_GRAPH_BACKEND_MODES = frozenset(
    {"FULL", "FULL_DECODE_ONLY", "PIECEWISE", "FULL_AND_PIECEWISE"}
)


@dataclass(frozen=True)
class ExecutionPlan:
    batch_partition: BatchPartition = BatchPartition.WHOLE_BATCH
    scheduling_policy: SchedulingPolicy = SchedulingPolicy.SERIAL
    execution_backend: ExecutionBackend = ExecutionBackend.EAGER
    num_ubatches: int = 1

    def __post_init__(self) -> None:
        # Strict positive-int validation: reject bool, float, str, and <= 0.
        if type(self.num_ubatches) is not int or self.num_ubatches < 1:
            raise ValueError(
                "num_ubatches must be a positive integer, got "
                f"{self.num_ubatches!r} ({type(self.num_ubatches).__name__})"
            )

    @property
    def uses_microbatch(self) -> bool:
        return self.batch_partition is BatchPartition.MICROBATCH

    @property
    def uses_dbo(self) -> bool:
        return self.scheduling_policy is SchedulingPolicy.DBO

    @property
    def uses_serial_microbatch(self) -> bool:
        return self.uses_microbatch and self.scheduling_policy is SchedulingPolicy.SERIAL

    @property
    def uses_graph(self) -> bool:
        return self.execution_backend is ExecutionBackend.GRAPH

    def validate(self) -> None:
        if self.batch_partition is BatchPartition.WHOLE_BATCH:
            if self.scheduling_policy is SchedulingPolicy.DBO:
                raise ValueError("whole_batch cannot use scheduling_policy='dbo'")
            if self.num_ubatches != 1:
                raise ValueError("whole_batch requires num_ubatches == 1")
        elif self.batch_partition is BatchPartition.MICROBATCH:
            if self.num_ubatches < 2:
                raise ValueError("microbatch requires num_ubatches >= 2")
            if self.scheduling_policy is SchedulingPolicy.DBO and self.num_ubatches != 2:
                raise ValueError("dbo scheduling requires num_ubatches == 2")


def _native_graph_mode(vllm_config: Any) -> str | None:
    """Return the native cudagraph mode name, or None when unavailable."""
    compilation_config = getattr(vllm_config, "compilation_config", None)
    mode = getattr(compilation_config, "cudagraph_mode", None)
    if mode is None:
        return None
    name = getattr(mode, "name", None)
    if isinstance(name, str):
        return name
    text = str(mode)
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text or None


def resolve_execution_plan(vllm_config: Any) -> ExecutionPlan:
    """Resolve the internal execution plan from native vLLM config only.

    There is no ``afd_config`` override: the public ``execution_plan`` config
    entry has been removed. Native flags are the single source of truth.
    """
    parallel = vllm_config.parallel_config
    enable_dbo = bool(getattr(parallel, "enable_dbo", False))
    ubatch_size = getattr(parallel, "ubatch_size", 0)
    if ubatch_size is None:
        ubatch_size = 0
    ubatch_size = int(ubatch_size)

    # V4.1 supports only whole-batch (0/1) or two-way microbatch (2).
    if ubatch_size not in (0, 1, 2):
        raise ValueError(
            "V4.1 AFD supports ubatch_size in {0, 1, 2}; got "
            f"{ubatch_size!r}. Use --ubatch-size 2 for serial microbatch or "
            "--enable-dbo for DBO."
        )

    if enable_dbo:
        partition = BatchPartition.MICROBATCH
        policy = SchedulingPolicy.DBO
        num_ubatches = 2
    elif ubatch_size == 2:
        partition = BatchPartition.MICROBATCH
        policy = SchedulingPolicy.SERIAL
        num_ubatches = 2
    else:
        partition = BatchPartition.WHOLE_BATCH
        policy = SchedulingPolicy.SERIAL
        num_ubatches = 1

    enforce_eager = bool(
        getattr(getattr(vllm_config, "model_config", None), "enforce_eager", True)
    )
    graph_mode = _native_graph_mode(vllm_config)
    if not enforce_eager and graph_mode in _GRAPH_BACKEND_MODES:
        backend = ExecutionBackend.GRAPH
    else:
        backend = ExecutionBackend.EAGER

    plan = ExecutionPlan(
        batch_partition=partition,
        scheduling_policy=policy,
        execution_backend=backend,
        num_ubatches=num_ubatches,
    )
    plan.validate()
    return plan


__all__ = [
    "BatchPartition",
    "ExecutionBackend",
    "ExecutionPlan",
    "resolve_execution_plan",
    "SchedulingPolicy",
]
