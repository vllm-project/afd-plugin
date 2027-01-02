# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# Description: Select matching AsyncMega JIT variants and URMA endpoint planes.
# Create: 2026-12-30
# Note: MIT covers this AsyncMega code. See the repository LICENSE.
# History: 2026-12-30 add the Ascend 950 communication policy.

"""Resolve the same options for offline compilation and collective setup."""

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path

_TRANSPORTS = ("mte", "urma")
_AIVS = 32
_DEFAULT_MESH = 10
_DEFAULT_P1 = 6
_DIGEST_BYTES = 16


def _integer(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name, str(default))
    if raw not in {str(i) for i in range(low, high + 1)}:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return int(raw)


def _flag(name: str, default: bool) -> bool:
    return bool(_integer(name, int(default), 0, 1))


def _split(direction: str, transport: str) -> tuple[int | None, int]:
    mesh_key = f"AFD_DG_{direction}_MESH_AIVS"
    p1_key = f"AFD_DG_{direction}_P1_AIVS"
    if transport not in _TRANSPORTS:
        raise ValueError(f"AFD_DG_{direction}_TRANSPORT must be mte or urma")
    # An explicit split replaces the default for this direction only. E.g.
    # MESH=8 reproduces the two-path Dispatch without inheriting six P1 cores.
    if transport == "urma" and mesh_key not in os.environ and p1_key not in os.environ:
        return _DEFAULT_MESH, _DEFAULT_P1
    mesh = None
    if direction == "COMBINE" or os.environ.get(mesh_key, "auto") != "auto":
        mesh = _integer(mesh_key, 0, 0, _AIVS)
    p1 = _integer(p1_key, 0, 0, _AIVS)
    if (mesh or 0) + p1 > _AIVS:
        raise ValueError(f"{mesh_key} + {p1_key} must be at most {_AIVS}")
    if transport == "mte" and (p1 or (direction == "COMBINE" and mesh)):
        raise ValueError(f"{direction} requires URMA for this plane assignment")
    return mesh, p1


@dataclass(frozen=True)
class OperatorOptions:
    dispatch: str
    combine: str
    dispatch_mesh: int | None
    dispatch_p1: int
    combine_mesh: int
    combine_p1: int
    bucket: bool
    early_reduce: bool

    @classmethod
    def resolve(cls, dispatch: str | None, combine: str) -> "OperatorOptions":
        if dispatch is None:
            dispatch = os.environ.get("AFD_DG_DISPATCH_TRANSPORT", "urma")
        dispatch_mesh, dispatch_p1 = _split("DISPATCH", dispatch)
        combine_mesh, combine_p1 = _split("COMBINE", combine)
        return cls(
            dispatch,
            combine,
            dispatch_mesh,
            dispatch_p1,
            combine_mesh or 0,
            combine_p1,
            _flag("AFD_DG_SEND_BUCKET", True),
            _flag("AFD_DG_EARLY_REDUCE", True),
        )

    @property
    def paired_mte(self) -> bool:
        return self.dispatch == "mte" and self.dispatch_mesh is not None

    @property
    def mesh_readers(self) -> int:
        return (self.dispatch_mesh or 0) if self.dispatch == "urma" else 0

    @property
    def switched_read(self) -> bool:
        return self.dispatch == "urma" and self.dispatch_mesh != _AIVS

    @property
    def explicit_plane(self) -> bool:
        return bool(
            self.combine_p1
            or self.dispatch_p1
            or self.combine_mesh
            or (self.dispatch_mesh is not None and self.switched_read)
        )

    def agreement(self, p2: list[bytes], p1: list[bytes]) -> list[int]:
        # Keep the vector length fixed across ranks, including when the node
        # inventory is inconsistent. A zero word denotes an invalid setting.
        digest = hashlib.sha256(b"".join(p2 + p1)).digest()
        return [
            _TRANSPORTS.index(self.dispatch) + 1,
            _TRANSPORTS.index(self.combine) + 1,
            1 if self.dispatch_mesh is None else 2 + self.dispatch_mesh,
            self.dispatch_p1 + 1,
            self.combine_mesh + 1,
            self.combine_p1 + 1,
            1 + self.bucket,
            1 + self.early_reduce,
            *(1 + b for b in digest[:_DIGEST_BYTES]),
        ]


# One word per option followed by a fixed-size endpoint digest.
AGREEMENT_WORDS = len(fields(OperatorOptions)) + _DIGEST_BYTES


def check_agreement(agreed: list[list[int]], fields: str) -> None:
    """A zero word records a local failure, including when all ranks fail."""
    if 0 in agreed[0] or any(peer != agreed[0] for peer in agreed[1:]):
        raise ValueError(f"Ranks must agree on valid {fields}, got {agreed}")


@contextmanager
def setup_phase(
    name: str, agree: Callable[[str, list[int], str], None]
) -> Iterator[None]:
    """Report a local error to peers before any rank enters the next phase."""
    try:
        yield
    except Exception as exc:
        agree(name, [0], f"{name} ({exc})")
        raise
    else:
        agree(name, [1], name)


@contextmanager
def channel_setup(
    plane: str,
    exchange: Callable[[int, str], list[int]],
    agree: Callable[[str, list[int], str], None],
) -> Iterator[Callable[[int], list[int]]]:
    """Every rank publishes one port or failure, then agrees on completion."""
    published = False

    def publish(port: int) -> list[int]:
        nonlocal published
        published = True
        ports = exchange(port, plane)
        # Check the entire round before Mesh selects its two local peers.
        if 0 in ports:
            raise RuntimeError(
                f"URMA {plane} endpoint setup failed on ranks "
                f"{[i for i, p in enumerate(ports) if not p]}"
            )
        return ports

    with setup_phase(f"channels/{plane}", agree):
        try:
            yield publish
            if not published:
                raise RuntimeError(f"URMA {plane} did not publish a port")
        finally:
            # Registration can throw before the native port callback. Match
            # the peers' Store or HCCL exchange without re-entering it.
            if not published:
                exchange(0, plane)


def switched_eids(
    routes: OperatorOptions, world: int
) -> tuple[list[bytes], list[bytes]]:
    """Resolve plane membership by address, independent of rank or link order."""
    if not routes.explicit_plane:
        return [], []
    path = Path(os.environ.get("AFD_DG_ROOTINFO", "/etc/hccl_rootinfo.json"))
    root = json.loads(path.read_bytes())
    # Only UBC_CTP selects P2 by EID. Paired UB_MEM uses pathMode.
    expected = {"2": 6}
    if routes.combine_p1 or routes.dispatch_p1:
        expected["1"] = 2
    planes: dict[str, list[bytes]] = {"1": [], "2": []}
    for card in root["rank_list"]:
        groups: dict[str, set[str]] = {}
        for level in card["level_list"]:
            if str(level["net_layer"]) != "1":
                continue
            for addr in level.get("rank_addr_list", []):
                plane = str(addr.get("plane_id", level.get("plane_id", "")))
                if plane not in expected or addr.get("addr_type") != "EID":
                    continue
                ports = addr["ports"]
                if isinstance(ports, str):
                    ports = ports.split(",")
                group = {
                    str(p).strip() for p in ports if str(p).strip() not in ("", "d2h")
                }
                if len(group) != expected[plane]:
                    continue
                eid = bytes.fromhex(
                    addr["addr"]
                    .lower()
                    .removeprefix("0x")
                    .replace(":", "")
                    .replace("-", "")
                )
                if (
                    len(eid) != 16
                    or plane in groups
                    or eid in planes["1"] + planes["2"]
                ):
                    raise ValueError(
                        f"Invalid or duplicate P{plane} endpoint in {path}"
                    )
                groups[plane] = group
                planes[plane].append(eid)
        if groups.keys() != expected.keys() or groups.get("1", set()) & groups["2"]:
            raise ValueError(
                f"Expected disjoint switched port groups {expected} in {path}"
            )
    if len(planes["2"]) < world:
        raise ValueError(f"Missing DG endpoints in {path}")
    return sorted(planes["2"]), sorted(planes["1"])
