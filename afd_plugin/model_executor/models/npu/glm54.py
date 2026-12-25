# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-constructible role components for GLM-5.4 AFD adapters.

The native GLM adapter supplies model-specific attention and MoE builders.  This
module owns the role-local FFN shell: one parameter owner per canonical module,
a logical-to-canonical call map, and the runner hooks consumed by the NPU
synchronous FFN runner.  It performs no device execution.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from afd_plugin.model_executor.ffn.execution import FfnExecutionCall
from afd_plugin.model_executor.models.npu.glm54_weights import (
    Glm54ExecutionPlan,
    Glm54FfnModule,
)


class _Glm54FfnLayer(nn.Module):
    """One canonical-layer holder with the native ``mlp`` attribute path."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Module()


class _Glm54FfnStack(nn.Module):
    """The ``model`` submodule holding one canonical slot per layer index."""

    def __init__(self, max_canonical_slot: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            _Glm54FfnLayer() for _ in range(max_canonical_slot + 1)
        )


class Glm54FfnShell(nn.Module):
    """Deduplicated FFN role shell built from a GLM execution plan.

    ``build_moe`` receives the canonical module descriptor and must build the
    native MoE block with that descriptor's prefix.  Only canonical modules are
    built; dense layers and repeated logical slots allocate no extra weights.
    """

    afd_requires_input_ids = False
    afd_requires_attention_routing = False

    def __init__(
        self,
        *,
        plan: Glm54ExecutionPlan,
        build_moe: Callable[[Glm54FfnModule], nn.Module],
    ) -> None:
        super().__init__()
        descriptors = plan.ffn_modules
        if not descriptors:
            raise ValueError("GLM-5.4 FFN shell requires at least one MoE module")
        self.plan = plan
        self._canonical_for_logical = {
            call.logical_slot: call.canonical_module_slot for call in plan.calls
        }
        max_canonical_slot = max(
            descriptor.canonical_module_slot for descriptor in descriptors
        )
        self.model = _Glm54FfnStack(max_canonical_slot)
        for descriptor in descriptors:
            layer = self.model.layers[descriptor.canonical_module_slot]
            layer.mlp = build_moe(descriptor)

    def get_ffn_execution_plan(self) -> tuple[FfnExecutionCall, ...]:
        return self.plan.ffn_execution_calls()

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return self.plan.canonical_modules

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        *,
        layer_idx: int,
        **_: object,
    ) -> torch.Tensor:
        canonical = self._canonical_for_logical.get(layer_idx)
        if canonical is None:
            raise ValueError(
                f"GLM-5.4 logical slot {layer_idx} is not a remote FFN call"
            )
        block = self.model.layers[canonical].mlp
        return block(hidden_states)


__all__ = ["Glm54FfnShell"]
