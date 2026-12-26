# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Explicit pair-plan configuration assembly without loading Mega operators."""

from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

_MISSING = object()
_EXTENSION_NAME = "afd_plugin._C_afd_async_mega"
_RUNTIME_NAME = "afd_plugin.connectors.npu.async_mega.mega_runtime"
_RUNTIME_PACKAGE = "afd_plugin.connectors.npu.async_mega"


@pytest.fixture
def mega_runtime():
    """Import the runtime with a temporary extension, restoring every cache."""
    afd_package = importlib.import_module("afd_plugin")
    runtime_package = importlib.import_module(_RUNTIME_PACKAGE)
    saved_extension = sys.modules.get(_EXTENSION_NAME)
    saved_runtime = sys.modules.get(_RUNTIME_NAME)
    saved_extension_attr = getattr(afd_package, "_C_afd_async_mega", _MISSING)
    saved_runtime_attr = getattr(runtime_package, "mega_runtime", _MISSING)

    sys.modules.pop(_RUNTIME_NAME, None)
    if saved_runtime_attr is not _MISSING:
        delattr(runtime_package, "mega_runtime")
    if saved_extension is None:
        extension = types.ModuleType(_EXTENSION_NAME)
        extension.__dict__.update(
            SPLIT_SEQUENCE_MAX=32, CommContextManager=object
        )
        sys.modules[_EXTENSION_NAME] = extension
    from afd_plugin.compat.npu import ops

    original_ensure = ops.ensure_mega_ops_available
    ops.ensure_mega_ops_available = lambda: None
    try:
        yield importlib.import_module(_RUNTIME_NAME)
    finally:
        ops.ensure_mega_ops_available = original_ensure
        sys.modules.pop(_RUNTIME_NAME, None)
        if hasattr(runtime_package, "mega_runtime"):
            delattr(runtime_package, "mega_runtime")
        if saved_runtime is not None:
            sys.modules[_RUNTIME_NAME] = saved_runtime
        if saved_runtime_attr is not _MISSING:
            runtime_package.mega_runtime = saved_runtime_attr
        if saved_extension is None:
            sys.modules.pop(_EXTENSION_NAME, None)
        else:
            sys.modules[_EXTENSION_NAME] = saved_extension
        if saved_extension_attr is _MISSING:
            if hasattr(afd_package, "_C_afd_async_mega"):
                delattr(afd_package, "_C_afd_async_mega")
        else:
            afd_package._C_afd_async_mega = saved_extension_attr


def _buffer(mega_runtime, rank: int = 2):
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


def test_legacy_17_value_path_is_unchanged(mega_runtime):
    buffer = _buffer(mega_runtime)
    values = buffer.launch_configuration(1, 32)
    assert len(values) == 17
    assert values[11] == 1 and values[13] == 32 and values[14] == 1
    assert buffer.launch == 1


def test_single_source_explicit_plan_uses_sentinels_for_unused_slot(
    mega_runtime,
):
    buffer = _buffer(mega_runtime)
    values = buffer.pair_configuration([(1, 7)])
    assert len(values) == 22
    assert values[11] == 1 and values[13] == 32 and values[14] == 1
    assert values[17:] == [1, 1, 7, -1, 0]
    assert buffer.launch == 1


def test_pair_plan_preserves_source_order_and_sequence(mega_runtime):
    buffer = _buffer(mega_runtime)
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
def test_invalid_explicit_plans_are_rejected_before_dispatch(
    mega_runtime, sources
):
    buffer = _buffer(mega_runtime)
    with pytest.raises(ValueError):
        buffer.pair_configuration(sources)


def test_explicit_plan_requires_a_moe_rank(mega_runtime):
    buffer = _buffer(mega_runtime, rank=0)
    with pytest.raises(ValueError, match="MoE rank"):
        buffer.pair_configuration([(0, 1)])
