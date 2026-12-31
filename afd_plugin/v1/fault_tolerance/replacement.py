# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Share local monotonic deadlines before the frontend's first utility RPC."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from uuid import UUID

from afd_plugin.config import AFDConfig


class ReplacementBudget:
    """One exclusive record per Worker in the same local service.

    Workers publish before rendezvous and read after plan exchange. The single
    frontend consumes the records after engine startup. Neither read polls or
    compares clocks across services. A partial or duplicate launch fails closed.
    """

    def __init__(self, config: AFDConfig, dp_size: int) -> None:
        assert config.change_id is not None and config.role_rank_offset is not None
        width = (
            int(config.connector_extra_config.get("attn_ranks_per_dp", 1))
            if config.is_attention_server
            else 1
        )
        self._published: Path | None = None
        start = config.role_rank_offset * width
        slot = f"{UUID(config.change_id).hex}-{config.role}-{start}"
        self.directory = Path(tempfile.gettempdir()) / f"afd-{slot}"
        self.directory.mkdir(mode=0o700, exist_ok=True)
        if sys.platform != "win32":
            info = self.directory.lstat()
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("Unsafe AFD replacement budget directory")
        self.records = {
            rank: self.directory / str(rank)
            for rank in range(start, start + dp_size * width)
        }

    def publish(self, role_rank: int, deadline: float) -> None:
        with self.records[role_rank].open("x", encoding="ascii") as record:
            self._published = self.records[role_rank]
            record.write(str(deadline))

    def discard(self) -> None:
        # Best effort on join failure. Never mask the original error or remove
        # another Worker's record on a duplicate start.
        if self._published is not None:
            with suppress(OSError):
                self._published.unlink(missing_ok=True)
                self.directory.rmdir()

    def earliest(self, *, consume: bool = False) -> float:
        deadlines = [
            float(path.read_text(encoding="ascii")) for path in self.records.values()
        ]
        if not all(math.isfinite(value) for value in deadlines):
            raise ValueError("Invalid AFD replacement deadline")
        if consume:
            for path in self.records.values():
                path.unlink()
            self.directory.rmdir()
        return min(deadlines)
