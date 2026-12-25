# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Ascend DeepSeek V4.1 AFD model integration."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import (
        AFDDeepseekV41DecoderLayer,
        AFDDeepseekV41ForCausalLM,
        AFDDeepseekV41Model,
    )

__all__ = [
    "AFDDeepseekV41DecoderLayer",
    "AFDDeepseekV41ForCausalLM",
    "AFDDeepseekV41Model",
]


def __getattr__(name: str):
    if name in __all__:
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
