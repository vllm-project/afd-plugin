# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Explicit pair-plan configuration assembly without loading Mega operators."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

# The runtime module imports the extension at module import time.  Keep this
# host test independent of a built Ascend extension and torch-npu, then restore
# the module table so other tests still see the real extension.
_original_extension = sys.modules.get("afd_plugin._C_afd_async_mega")
if _original_extension is None:
    sys.modules["afd_plugin._C_afd_async_mega"] = types.ModuleType(
        "afd_plugin._C_afd_async_mega"
    )
    sys.modules["afd_plugin._C_afd_async_mega"].__dict__.update(
        SPLIT_SEQUENCE_MAX=32, CommContextManager=object
    )

from afd_plugin.compat.npu import ops  # noqa: E402

_original_ensure = ops.ensure_mega_ops_available
ops.ensure_mega_ops_available = lambda: None
try:
    from afd_plugin.connectors.npu.async_mega import mega_runtime  # noqa: E402
finally:
    ops.ensure_mega_ops_available = _original_ensure
    if _original_extension is None:
        sys.modules.pop("afd_plugin._C_afd_async_mega", None)
    else:
        sys.modules["afd_plugin._C_afd_async_mega"] = _original_extension


def _buffer(rank: int = 2):
    buffer = object.__new__(mega_runtime.SplitBuffer)
    buffer.rank = rank
    buffer.layout = SimpleNamespace(
        attention_ranks=2,
        attn_ranks_per_dp=1,
        capacity=32,
    )
    buffer.launch = 0
    buffer._configuration = [
        2,
        2,
        8,
        32,
        1024,
        512,
        2,
        4,
        0,
        0,
        65536,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
    return buffer


def test_legacy_17_value_path_is_unchanged():
    buffer = _buffer()
    values = buffer.launch_configuration(1, 32)
    assert len(values) == 17
    assert values[11] == 1 and values[13] == 32 and values[14] == 1
    assert buffer.launch == 1


def test_single_source_explicit_plan_uses_sentinels_for_unused_slot():
    buffer = _buffer()
    values = buffer.pair_configuration([(1, 7)])
    assert len(values) == 22
    assert values[11] == 1 and values[13] == 32 and values[14] == 1
    assert values[17:] == [1, 1, 7, -1, 0]
    assert buffer.launch == 1


def test_pair_plan_preserves_source_order_and_sequence():
    buffer = _buffer()
    values = buffer.pair_configuration([(0, 7), (1, 19)])
    assert len(values) == 22
    assert values[17:] == [2, 0, 7, 1, 19]
    assert buffer.launch == 1


@pytest.mark.parametrize(
    "sources",
    [
        [],
        [(0, 1), (1, 2), (0, 3)],
        [(0, 1), (0, 2)],
        [(2, 1)],
        [(0, 0)],
        [(0, 33)],
        [(True, 1)],
    ],
)
def test_invalid_explicit_plans_are_rejected_before_dispatch(sources):
    buffer = _buffer()
    with pytest.raises(ValueError):
        buffer.pair_configuration(sources)


def test_explicit_plan_requires_a_moe_rank():
    buffer = _buffer(rank=0)
    with pytest.raises(ValueError, match="MoE rank"):
        buffer.pair_configuration([(0, 1)])
