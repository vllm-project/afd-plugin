# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host construction of the GLM-5.4 deduplicated FFN role shell."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.model_executor.ffn.execution import FfnExecutionCall  # noqa: E402
from afd_plugin.model_executor.models.npu.glm54 import Glm54FfnShell  # noqa: E402
from afd_plugin.model_executor.models.npu.glm54_weights import (  # noqa: E402
    Glm54ExecutionPlan,
    Glm54FfnCall,
)


def _plan() -> Glm54ExecutionPlan:
    return Glm54ExecutionPlan(
        calls=(
            Glm54FfnCall(0, 26, 26, 26, 0, 0),
            Glm54FfnCall(1, 54, 26, 26, 0, 0),
            Glm54FfnCall(2, 82, 54, 82, 1, 1),
        ),
        physical_banks=(26, 54),
        canonical_modules=(26, 82),
    )


def _shell() -> tuple[Glm54FfnShell, list[str]]:
    built: list[str] = []

    def build_moe(descriptor):
        built.append(descriptor.module_prefix)
        return torch.nn.Linear(1, 1, bias=False)

    return Glm54FfnShell(plan=_plan(), build_moe=build_moe), built


def test_shell_builds_only_canonical_moe_modules_and_preserves_prefixes():
    shell, built = _shell()

    assert built == [
        "model.layers.26.mlp",
        "model.layers.82.mlp",
    ]
    assert shell.get_experts_layer_indices() == (26, 82)
    parameter_names = set(dict(shell.named_parameters()))
    assert parameter_names == {
        "model.layers.26.mlp.weight",
        "model.layers.82.mlp.weight",
    }


def test_shell_maps_logical_calls_to_the_same_canonical_module():
    shell, _ = _shell()
    parameters = dict(shell.named_parameters())
    parameters["model.layers.26.mlp.weight"].data.fill_(2.0)
    parameters["model.layers.82.mlp.weight"].data.fill_(3.0)
    hidden = torch.tensor([[1.0]])

    loop1 = shell.compute_ffn_output(hidden, layer_idx=26)
    loop2 = shell.compute_ffn_output(hidden, layer_idx=54)
    coda = shell.compute_ffn_output(hidden, layer_idx=82)

    torch.testing.assert_close(loop1, loop2)
    torch.testing.assert_close(coda, torch.tensor([[3.0]]))
    assert shell.get_ffn_execution_plan() == (
        FfnExecutionCall(26, 26),
        FfnExecutionCall(54, 26),
        FfnExecutionCall(82, 82),
    )


def test_shell_rejects_dense_or_unknown_logical_slots():
    shell, _ = _shell()
    with pytest.raises(ValueError, match="not a remote FFN call"):
        shell.compute_ffn_output(torch.tensor([[1.0]]), layer_idx=0)
