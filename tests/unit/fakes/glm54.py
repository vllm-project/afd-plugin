# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Synthetic GLM-5.4 loop geometry for host tests."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Glm54TestLayout:
    """Mirror the native layout fields used by the host manifest."""

    start: int
    loop_layers: int
    cycles: int
    physical_layers: int

    @property
    def first_loop_end(self) -> int:
        return self.start + self.loop_layers

    @property
    def coda_start(self) -> int:
        return self.start + self.cycles * self.loop_layers

    @property
    def coda_shift(self) -> int:
        return (self.cycles - 1) * self.loop_layers

    @property
    def effective_layers(self) -> int:
        return self.physical_layers + self.coda_shift

    def physical_layer(self, slot: int) -> int:
        if slot < self.start:
            return slot
        if slot < self.coda_start:
            return self.start + (slot - self.start) % self.loop_layers
        return slot - self.coda_shift
