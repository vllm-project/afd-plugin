# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Platform helpers for host-side vLLM tests."""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest


def use_cpu_moe_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build CPU test runners with vLLM's factory even after Ascend patches it.

    vLLM-Ascend replaces the factory under several vLLM module names. Restore
    every one: the experts-factory swap compares a model module's name with the
    package's, and an FFN shell calls the package's directly.
    """
    ascend_patch = sys.modules.get("vllm_ascend.patch.platform.patch_fused_moe")
    if ascend_patch is None:
        return
    for name, module in list(sys.modules.items()):
        if name.startswith("vllm.") and hasattr(module, "FusedMoEFactory"):
            monkeypatch.setattr(
                module, "FusedMoEFactory", ascend_patch._original_FusedMoE
            )


def run_moe_runner_on_host(
    monkeypatch: pytest.MonkeyPatch,
    runner: Any,
    select_experts: Callable[..., Any],
) -> None:
    """Run vLLM's MoE runner on the host: its custom op and top-k kernel need
    CUDA, so call ``_forward_impl`` directly, without DP metadata, and route
    with ``select_experts``."""
    # Deferred: this fakes module must import on CPU-only hosts without vLLM.
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    monkeypatch.setattr(
        moe_runner, "get_forward_context", lambda: SimpleNamespace(dp_metadata=None)
    )
    monkeypatch.setattr(
        runner,
        "_forward_entry",
        lambda states, logits, shared_input, input_ids, *_: runner._forward_impl(
            states, logits, shared_input, input_ids
        ),
    )
    monkeypatch.setattr(runner.router, "select_experts", select_experts)


def cuda_like_platform(monkeypatch: pytest.MonkeyPatch) -> type:
    """A platform that maps device ids like vLLM's CUDA platform, starting with
    no assigned physical ids and no ``CUDA_VISIBLE_DEVICES``."""
    # Deferred: this fakes module must import on CPU-only hosts without vLLM.
    from vllm.platforms import interface

    class CudaLikePlatform(interface.Platform):
        device_control_env_var = "CUDA_VISIBLE_DEVICES"

    # vLLM keeps the assigned ids process-wide; start every case unset.
    monkeypatch.setattr(interface, "_assigned_physical_gpu_ids", None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return CudaLikePlatform
