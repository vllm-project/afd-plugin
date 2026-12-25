# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD forward-context row extents without constructing an NPU runtime."""

from types import SimpleNamespace

import pytest

from afd_plugin.compat.npu.forward_context import (
    get_afd_parent_rows,
    inherit_afd_parent_rows,
    set_afd_parent_rows,
)


def _context(**additional_kwargs):
    return SimpleNamespace(additional_kwargs=dict(additional_kwargs))


def test_parent_rows_are_immutable_values_copied_to_every_child():
    children = [_context(), _context()]
    set_afd_parent_rows(children, 129)
    assert [get_afd_parent_rows(child, default_rows=7) for child in children] == [
        129,
        129,
    ]
    children[0].additional_kwargs["afd_parent_rows"] = 1
    assert children[1].additional_kwargs["afd_parent_rows"] == 129


def test_nested_context_inherits_outer_extent_before_using_prepared_default():
    outer = _context(afd_parent_rows=2048)
    inner = _context()
    assert inherit_afd_parent_rows(outer, inner, default_rows=17) == 2048
    assert inner.additional_kwargs["afd_parent_rows"] == 2048

    unprepared = _context()
    assert inherit_afd_parent_rows(unprepared, _context(), default_rows=9) == 9
    assert unprepared.additional_kwargs == {}


def test_missing_parent_extent_uses_the_current_unsplit_execution_extent():
    context = _context()
    assert get_afd_parent_rows(context, default_rows=127) == 127
    assert "afd_parent_rows" not in context.additional_kwargs


@pytest.mark.parametrize("rows", [True, -1, 1.5, "128", None])
def test_invalid_parent_extent_is_rejected(rows):
    with pytest.raises((TypeError, ValueError)):
        set_afd_parent_rows([_context()], rows)
    with pytest.raises((TypeError, ValueError)):
        get_afd_parent_rows(_context(afd_parent_rows=rows), default_rows=8)
