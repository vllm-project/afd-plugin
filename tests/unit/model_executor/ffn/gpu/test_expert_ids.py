# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU checks of ``globalize_topk_ids``' arguments; ``tests/gpu`` checks the
rule on the Triton kernel."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.model_executor.ffn.gpu.expert_ids import (  # noqa: E402
    globalize_topk_ids,
)


@pytest.mark.parametrize(
    ("out_shape", "message"),
    [((2, 1), "differ"), ((2, 2), "CUDA tensors")],
    ids=["shape", "cpu"],
)
def test_ids_the_kernel_cannot_take_are_rejected(out_shape, message):
    with pytest.raises(ValueError, match=message):
        globalize_topk_ids(
            torch.zeros(2, 2, dtype=torch.int32),
            torch.zeros(out_shape, dtype=torch.int32),
            rank_expert_offset=0,
            num_local_experts=1,
        )
