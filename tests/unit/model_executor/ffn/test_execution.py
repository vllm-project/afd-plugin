# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host contract for model-provided FFN execution plans."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from afd_plugin.model_executor.ffn.execution import (
    FfnExecutionCall,
    resolve_ffn_execution_plan,
)


def test_model_plan_keeps_logical_and_moe_indices_separate():
    calls = (
        FfnExecutionCall(logical_layer_idx=26, moe_layer_idx=26),
        FfnExecutionCall(logical_layer_idx=54, moe_layer_idx=26),
        FfnExecutionCall(logical_layer_idx=82, moe_layer_idx=82),
    )
    model = SimpleNamespace(get_ffn_execution_plan=lambda: calls)

    assert resolve_ffn_execution_plan(model) == calls


def test_models_without_a_plan_use_the_legacy_runner_path():
    assert resolve_ffn_execution_plan(SimpleNamespace()) is None
    model = SimpleNamespace(get_ffn_execution_plan=lambda: None)
    assert resolve_ffn_execution_plan(model) is None


def test_empty_plan_is_rejected_instead_of_skipping_all_ffn_calls():
    model = SimpleNamespace(get_ffn_execution_plan=lambda: ())

    with pytest.raises(ValueError, match="must not be empty"):
        resolve_ffn_execution_plan(model)


@pytest.mark.parametrize(
    "call",
    [
        FfnExecutionCall(logical_layer_idx=-1, moe_layer_idx=0),
        FfnExecutionCall(logical_layer_idx=0, moe_layer_idx=-1),
    ],
)
def test_negative_indices_are_rejected(call):
    model = SimpleNamespace(get_ffn_execution_plan=lambda: (call,))

    with pytest.raises(ValueError, match="non-negative"):
        resolve_ffn_execution_plan(model)


def test_untyped_plan_entries_are_rejected():
    model = SimpleNamespace(get_ffn_execution_plan=lambda: ((0, 0),))

    with pytest.raises(TypeError, match="FfnExecutionCall"):
        resolve_ffn_execution_plan(model)
