# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Execution plan normalization for AFD microbatches and scheduling."""

from __future__ import annotations

import os
from collections.abc import Mapping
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


@dataclass(frozen=True)
class ExecutionPlan:
    batch_partition: BatchPartition = BatchPartition.WHOLE_BATCH
    scheduling_policy: SchedulingPolicy = SchedulingPolicy.SERIAL
    execution_backend: ExecutionBackend = ExecutionBackend.EAGER
    num_ubatches: int = 1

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

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ExecutionPlan:
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"execution_plan must be a mapping, got {type(raw).__name__}"
            )
        allowed = {"batch_partition", "scheduling_policy", "execution_backend", "num_ubatches"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown execution_plan keys: {sorted(unknown)!r}")

        batch_partition = BatchPartition(raw.get("batch_partition", "whole_batch"))
        scheduling_policy = SchedulingPolicy(raw.get("scheduling_policy", "serial"))
        execution_backend = ExecutionBackend(raw.get("execution_backend", "eager"))
        num_ubatches = raw.get("num_ubatches")
        if num_ubatches is None:
            num_ubatches = 2 if batch_partition is BatchPartition.MICROBATCH else 1
        else:
            num_ubatches = int(num_ubatches)

        plan = cls(
            batch_partition=batch_partition,
            scheduling_policy=scheduling_policy,
            execution_backend=execution_backend,
            num_ubatches=num_ubatches,
        )
        plan.validate()
        return plan

    def to_mapping(self) -> dict[str, Any]:
        return {
            "batch_partition": self.batch_partition.value,
            "scheduling_policy": self.scheduling_policy.value,
            "execution_backend": self.execution_backend.value,
            "num_ubatches": self.num_ubatches,
        }


def resolve_execution_plan(vllm_config: Any, afd_config: Any | None = None) -> ExecutionPlan:
    if afd_config is None:
        from afd_plugin.config import parse_optional_afd_config

        afd_config = parse_optional_afd_config(vllm_config, validate=False)

    if afd_config is not None and afd_config.execution_plan is not None:
        return ExecutionPlan.from_mapping(afd_config.execution_plan)

    parallel = vllm_config.parallel_config
    enable_dbo = bool(getattr(parallel, "enable_dbo", False))
    ubatch_size = int(getattr(parallel, "ubatch_size", 0) or 0)
    use_ubatching = bool(
        getattr(parallel, "use_ubatching", enable_dbo or ubatch_size > 1)
    )
    num_ubatches = int(
        getattr(parallel, "num_ubatches", 2 if enable_dbo else max(1, ubatch_size))
    )

    if enable_dbo:
        partition = BatchPartition.MICROBATCH
        policy = SchedulingPolicy.DBO
        num_ubatches = 2
    elif use_ubatching and num_ubatches > 1:
        partition = BatchPartition.MICROBATCH
        policy = SchedulingPolicy.SERIAL
    else:
        partition = BatchPartition.WHOLE_BATCH
        policy = SchedulingPolicy.SERIAL
        num_ubatches = 1

    enforce_eager = bool(
        getattr(getattr(vllm_config, "model_config", None), "enforce_eager", True)
    )
    graph_env = os.getenv("AFD_V41_DECODE_GRAPH") == "1" or os.getenv("AFD_V41_DBO_GRAPH") == "1"
    backend = ExecutionBackend.GRAPH if (not enforce_eager or graph_env) else ExecutionBackend.EAGER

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
