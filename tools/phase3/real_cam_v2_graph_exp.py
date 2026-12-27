#!/usr/bin/env python3
"""Phase 3 CAM V2 graph-replay real-operator test harness (Ascend 950, host 141.61.133.127).

Loads libafd_async_opapi_v2.so (legacy 116d6a80 vs candidate) via ctypes with
RTLD_NOW | RTLD_LOCAL, verifies SHA-256 against /proc/self/maps inside each
isolated subprocess, and runs the frozen case matrix against the real ACL ops.

Modes:
  --self-test                                   CPU-only schema/plan/orchestration check
  --variant legacy    --case frozen-100
  --variant candidate --case da-100 | da-1000 | pa-r1 | lifecycle | var-tokens
  --variant candidate --case neg-stale-gen | neg-partial-f
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

HARNESS_VERSION = "p3-cam-v2-graph-replay/1"
CAM_V2_GRAPH_ABI_ID = 0x43414D5632475231  # "CAMV2GR1"
LIB_NAME = "libafd_async_opapi_v2.so"

LEGACY_COMMIT = "116d6a80"
DEFAULT_ARTIFACT_ROOT = f"/tmp/p3_cam_v2_127_{os.getuid()}/artifacts"

# ----------------------------------------------------------------- frozen ABI --
OLD_V2_SYMBOLS: tuple[str, ...] = (
    "aclnnAfdAsyncDispatchSendV2GetWorkspaceSize",
    "aclnnAfdAsyncDispatchSendV2",
    "aclnnAfdAsyncCombineRecvV2GetWorkspaceSize",
    "aclnnAfdAsyncCombineRecvV2",
)
NEW_GRAPH_SYMBOLS: tuple[str, ...] = (
    "aclnnAfdCamV2DispatchSendGraphGetWorkspaceSize",
    "aclnnAfdCamV2DispatchSendGraph",
    "aclnnAfdCamV2CombineRecvGraphGetWorkspaceSize",
    "aclnnAfdCamV2CombineRecvGraph",
)
ABI_ID_SYMBOL = "afdCamV2GraphReplayAbiId"

# Frozen symbol plan per variant (what the loader MUST find in the .so).
FROZEN_SYMBOL_PLAN: dict[str, dict[str, Any]] = {
    "legacy": {
        "required": list(OLD_V2_SYMBOLS),
        "forbidden": list(NEW_GRAPH_SYMBOLS) + [ABI_ID_SYMBOL],
        "abi_id": None,
    },
    "candidate": {
        "required": list(OLD_V2_SYMBOLS) + list(NEW_GRAPH_SYMBOLS) + [ABI_ID_SYMBOL],
        "forbidden": [],
        "abi_id": CAM_V2_GRAPH_ABI_ID,
    },
}

# Token list template: [C, C//2, 17, 1, 0, C+1]; first five must succeed.
def token_list(capacity: int) -> list[int]:
    return [capacity, capacity // 2, 17, 1, 0, capacity + 1]


CAPTURE_CAPACITY = 128
PA_R1 = {"capacity": 32768, "round_tokens": 32768, "r": 0, "R": 1}

# Case matrix: (variant, case) -> spec. `expect` is the required outcome.
CASE_MATRIX: dict[str, dict[str, Any]] = {
    ("legacy", "frozen-100"): {
        "replays": 100,
        "expect": "generation-frozen",
        "symbols": "old-v2",
        "desc": "old V2 DS/CR, 100 replays, generation stays at captured value",
    },
    ("candidate", "da-100"): {
        "replays": 100, "expect": "da-continuous", "symbols": "graph",
        "desc": "DA continuous 1..N over 100 replays, zero gaps/duplicates",
    },
    ("candidate", "da-1000"): {
        "replays": 1000, "expect": "da-continuous", "symbols": "graph",
        "desc": "DA continuous 1..N over 1000 replays, zero gaps/duplicates",
    },
    ("candidate", "pa-r1"): {
        "replays": 1, "expect": "pa-range", "symbols": "graph", **PA_R1,
        "desc": "PA C=rt=32768, r=0, R=1",
    },
    ("candidate", "lifecycle"): {
        "replays": 1, "expect": "monotonic-continuation", "symbols": "graph",
        "desc": "Eager -> Capture -> Replay -> Eager on one domain/cell, no reset",
    },
    ("candidate", "var-tokens"): {
        "replays": 6, "expect": "var-tokens", "symbols": "graph",
        "desc": "[C, C//2, 17, 1, 0, C+1] without recapture; C+1 -> explicit error",
    },
    ("candidate", "neg-stale-gen"): {
        "replays": 1, "expect": "cr-must-not-complete", "symbols": "graph", "negative": True,
        "desc": "one stale-generation sector; CR must NOT complete before short watchdog",
    },
    ("candidate", "neg-partial-f"): {
        "replays": 1, "expect": "cr-must-not-complete", "symbols": "graph", "negative": True,
        "desc": "omit last expected-F sector; CR must NOT complete before short watchdog",
    },
}

# JSON report schema (validated by --self-test).
REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["harness", "schema_version", "npu_pass_claimed", "mode", "results", "all_pass"],
    "properties": {
        "harness": {"type": "string"},
        "schema_version": {"type": "integer"},
        "npu_pass_claimed": {"type": "boolean"},
        "mode": {"type": "string"},
        "so_path": {"type": ["string", "null"]},
        "so_sha256": {"type": ["string", "null"]},
        "abi_id": {"type": ["integer", "null"]},
        "results": {"type": "array", "items": {
            "type": "object",
            "required": ["variant", "case", "pass", "status", "timed_out", "elapsed_s", "checks"],
            "properties": {
                "variant": {"type": "string"},
                "case": {"type": "string"},
                "pass": {"type": "boolean"},
                "status": {"type": "string", "enum": ["pass", "fail", "timeout", "error", "skipped", "validated"]},
                "timed_out": {"type": "boolean"},
                "elapsed_s": {"type": "number"},
                "checks": {"type": "array"},
                "detail": {"type": "object"},
            },
        }},
        "all_pass": {"type": "boolean"},
    },
}
SCHEMA_VERSION = 1


# ------------------------------------------------------------------ schema ----
def _type_ok(value: Any, typ: Any) -> bool:
    types = typ if isinstance(typ, list) else [typ]
    py = {"string": str, "integer": int, "boolean": bool, "number": (int, float), "object": dict, "array": list, "null": type(None)}
    return any(isinstance(value, py[t]) and not (t in ("integer",) and isinstance(value, bool)) for t in types if t in py)


def validate_report(report: dict[str, Any], schema: dict[str, Any] = REPORT_SCHEMA) -> list[str]:
    """Minimal JSON-schema validator (no external deps). Returns list of errors."""
    errs: list[str] = []
    if not _type_ok(report, schema.get("type", "object")):
        return [f"root type != {schema.get('type')}"]
    for req in schema.get("required", []):
        if req not in report:
            errs.append(f"missing required key '{req}'")
    for key, prop in schema.get("properties", {}).items():
        if key not in report or "type" not in prop:
            continue
        if not _type_ok(report[key], prop["type"]):
            errs.append(f"'{key}' type mismatch")
            continue
        if "enum" in prop and report[key] not in prop["enum"]:
            errs.append(f"'{key}' not in enum")
        if prop["type"] == "object":
            errs.extend(f"{key}.{e}" for e in validate_report(report[key], prop))
        if prop["type"] == "array" and "items" in prop:
            for i, item in enumerate(report[key]):
                errs.extend(f"{key}[{i}].{e}" for e in validate_report(item, prop["items"]))
    return errs


def make_report(mode: str, so_path: str | None = None) -> dict[str, Any]:
    return {
        "harness": HARNESS_VERSION,
        "schema_version": SCHEMA_VERSION,
        "npu_pass_claimed": False,
        "mode": mode,
        "so_path": so_path,
        "so_sha256": None,
        "abi_id": None,
        "results": [],
        "all_pass": False,
    }


def make_result(variant: str, case: str, status: str, checks: list[dict[str, Any]] | None = None,
                detail: dict[str, Any] | None = None, timed_out: bool = False,
                elapsed_s: float = 0.0) -> dict[str, Any]:
    return {
        "variant": variant, "case": case,
        "pass": status in ("pass", "validated"),
        "status": status, "timed_out": timed_out, "elapsed_s": round(elapsed_s, 3),
        "checks": checks or [], "detail": detail or {},
    }


# ---------------------------------------------------------------- library ----
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def mapped_sha256_from_proc(so_path: str) -> str | None:
    """Return sha256 of the file that is actually mmapped from /proc/self/maps."""
    target = os.path.realpath(so_path)
    mapped: set[str] = set()
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].strip() and os.path.realpath(parts[5].strip()) == target:
                mapped.add(parts[5].strip())
    if not mapped:
        return None
    return sha256_file(next(iter(mapped)))


@dataclass
class LoadedLib:
    path: str
    sha256: str
    mapped_sha256: str | None
    handle: ctypes.CDLL
    symbols: dict[str, Any] = field(default_factory=dict)
    abi_id: int | None = None

    def fn(self, name: str) -> Any:
        return self.symbols[name]


def load_library(so_path: str, variant: str) -> LoadedLib:
    """Load with RTLD_NOW|RTLD_LOCAL and verify the mapping against the on-disk file."""
    path = os.path.abspath(so_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    expected_sha = sha256_file(path)
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_NOW | ctypes.RTLD_LOCAL)
    mapped = mapped_sha256_from_proc(path)
    if mapped is None:
        raise RuntimeError(f"{path} not found in /proc/self/maps after dlopen")
    if mapped != expected_sha:
        raise RuntimeError(f"mapped file sha256 {mapped} != on-disk {expected_sha} for {path}")
    loaded = LoadedLib(path=path, sha256=expected_sha, mapped_sha256=mapped, handle=lib)
    plan = FROZEN_SYMBOL_PLAN[variant]
    for name in plan["required"]:
        loaded.symbols[name] = getattr(lib, name)  # raises AttributeError if missing
    for name in plan["forbidden"]:
        if hasattr(lib, name):
            raise RuntimeError(f"{variant}: forbidden symbol {name} present in {path}")
    for name in OLD_V2_SYMBOLS + NEW_GRAPH_SYMBOLS:
        if name in loaded.symbols:
            loaded.symbols[name].restype = ctypes.c_int  # aclnnStatus
    if ABI_ID_SYMBOL in loaded.symbols:
        fn = loaded.symbols[ABI_ID_SYMBOL]
        fn.restype = ctypes.c_uint64
        fn.argtypes = []
        loaded.abi_id = int(fn())
        if loaded.abi_id != plan["abi_id"]:
            raise RuntimeError(f"ABI id 0x{loaded.abi_id:x} != expected 0x{plan['abi_id']:x}")
    return loaded


# ------------------------------------------------------- ctypes ABI layouts --
# Mirrors cam_v2_graph_txn.hpp / afd_native_return_protocol.hpp / dispatch protocol.

class CamV2IssueDomain(ctypes.Structure):
    _fields_ = [("next_generation", ctypes.c_uint64), ("pad", ctypes.c_uint8 * 120)]


class CamV2TxnCell(ctypes.Structure):
    _fields_ = [
        ("base_generation", ctypes.c_uint64),
        ("phase", ctypes.c_uint32), ("mode", ctypes.c_uint32),
        ("reserved_rounds", ctypes.c_uint32), ("issued_round", ctypes.c_uint32),
        ("valid_tokens", ctypes.c_uint32), ("error", ctypes.c_uint32),
        ("pad", ctypes.c_uint8 * 96),
    ]


class AfdReturnSector(ctypes.Structure):
    _fields_ = [("generation", ctypes.c_uint64), ("pad", ctypes.c_uint8 * 24)]


class AfdReturnSource(ctypes.Structure):
    _fields_ = [("sector", AfdReturnSector * 4)]


class AfdReturnControl(ctypes.Structure):
    _fields_ = [("source", AfdReturnSource * 4)]


class AfdDispatchReady(ctypes.Structure):
    # offsetof(AfdDispatchReady, generation) == 0 (frozen ABI).
    _fields_ = [("generation", ctypes.c_uint64), ("pa_base_generation", ctypes.c_uint64), ("pad", ctypes.c_uint8 * 112)]


assert ctypes.sizeof(CamV2IssueDomain) == 128 and ctypes.sizeof(CamV2TxnCell) == 128
assert ctypes.sizeof(AfdReturnSector) == 32 and ctypes.sizeof(AfdReturnControl) == 512
assert ctypes.sizeof(AfdDispatchReady) == 128

TXN_MODE_DA, TXN_MODE_PA = 1, 2
PHASE_EMPTY, PHASE_READY, PHASE_ERROR = 0, 1, 2
ERR_NONE, ERR_TOKEN_OVERFLOW, ERR_NOT_ARMED = 0, 1, 3
NUM_F_SOURCES = 4  # AfdReturnControl source[f % 4].sector[f / 4]


# ------------------------------------------------------------ NPU runtime ----
class RealOpUnavailable(RuntimeError):
    """Raised when a case needs the real aclnn ops but no binding glue is available."""


class HarnessError(AssertionError):
    pass


def check(name: str, cond: bool, **detail: Any) -> dict[str, Any]:
    return {"name": name, "pass": bool(cond), **detail}


def require(ck: dict[str, Any]) -> None:
    if not ck["pass"]:
        raise HarnessError(f"check failed: {ck['name']} {json.dumps({k: v for k, v in ck.items() if k not in ('name', 'pass')})}")


torch = None  # imported lazily inside CamV2Runtime (self-test must stay CPU-only)


def _import_torch():
    global torch
    if torch is None:
        torch = __import__("torch")
    return torch


class CamV2Runtime:
    """Owns device buffers (domain, cell, ready, return control, payload) and graphs.

    Teardown order is fixed and reverse: synchronize -> release graph -> tensors
    -> stream -> (domain is a tensor, released with tensors).
    """

    def __init__(self, device_idx: int, capacity: int, num_f: int = NUM_F_SOURCES, meta: dict[str, Any] | None = None) -> None:
        import torch_npu  # noqa: F401, PLC0415

        self.torch = torch = _import_torch()
        torch.npu.set_device(device_idx)
        self.device = torch.device(f"npu:{device_idx}")
        self.capacity = capacity
        self.num_f = max(1, min(num_f, NUM_F_SOURCES))
        self.stream = torch.npu.Stream(device=self.device)
        self.graphs: list[Any] = []
        self.tensors: list[Any] = []
        self.domain = self._alloc(128)      # CamV2IssueDomain
        self.cell = self._alloc(128)        # CamV2TxnCell
        self.ready = self._alloc(128)       # AfdDispatchReady
        self.ret = self._alloc(512)         # AfdReturnControl
        self.payload = torch.zeros((capacity, 64), dtype=torch.bfloat16, device=self.device)
        self.gen_history = torch.zeros((4096,), dtype=torch.int64, device=self.device)
        self.hist_len = 0
        self.tensors += [self.payload, self.gen_history]
        self.valid_tokens = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.tensors.append(self.valid_tokens)
        self.captured_gen: int | None = None
        self.meta = meta or {}

    def _alloc(self, nbytes: int):
        t = self.torch.zeros((nbytes,), dtype=self.torch.int8, device=self.device)
        self.tensors.append(t)
        return t

    @staticmethod
    def u64(buf, offset_bytes: int):
        """1-element int64 view of an 8-byte field inside an int8 control buffer."""
        assert offset_bytes % 8 == 0
        return buf[offset_bytes:offset_bytes + 8].view(torch.int64)[0:1]

    @staticmethod
    def u32(buf, offset_bytes: int):
        assert offset_bytes % 4 == 0
        return buf[offset_bytes:offset_bytes + 4].view(torch.int32)[0:1]

    def sync(self) -> None:
        self.torch.npu.synchronize(self.device)

    def host_read(self, t) -> int:
        self.sync()
        return int(t.item())

    # ---- graph capture -----------------------------------------------------
    def capture(self, body: Callable[[], None]) -> Any:
        torch = self.torch
        self.sync()
        self.stream.wait_stream(torch.npu.current_stream(self.device))
        with torch.npu.stream(self.stream):
            body()  # warmup on the same continuous state
        self.sync()
        torch.npu.current_stream(self.device).wait_stream(self.stream)
        g = torch.npu.NPUGraph()
        try:
            with torch.npu.graph(g, stream=self.stream):
                body()
        except Exception:
            del g
            raise
        self.graphs.append(g)
        self.sync()
        return g

    def record_gen(self) -> None:
        if self.hist_len < self.gen_history.shape[0]:
            self.gen_history[self.hist_len:self.hist_len + 1].copy_(self.u64(self.ret, 0))
            self.hist_len += 1

    # ---- teardown (reverse order) -----------------------------------------
    def teardown(self) -> dict[str, Any]:
        order = []
        try:
            self.sync(); order.append("synchronize")
            while self.graphs:
                self.graphs.pop(); order.append("release_graph")
            while self.tensors:
                self.tensors.pop(); order.append("release_tensor")
            self.payload = self.gen_history = self.domain = self.cell = None
            self.ready = self.ret = self.valid_tokens = None
            self.stream = None; order.append("release_stream")
            self.torch.npu.empty_cache(); order.append("empty_cache")
        except Exception as exc:  # pragma: no cover - best effort
            order.append(f"teardown_error:{exc}")
        return {"teardown_order": order}


class DeviceOnlyPeer:
    """Graph-captured torch_npu peer: ONLY reads ready.generation, writes payload + ALL return sectors.

    NEVER touches CamV2TxnCell and never sees host expected values.
    """

    def __init__(self, rt: CamV2Runtime) -> None:
        self.rt = rt
        self.graph = rt.capture(self._body)

    def _body(self) -> None:
        torch, rt = self.rt.torch, self.rt
        gen = rt.u64(rt.ready, 0)
        cap = rt.payload.shape[0]
        idx = torch.arange(cap, device=rt.device, dtype=torch.int64).unsqueeze(1)
        mask = (idx < rt.valid_tokens).to(rt.payload.dtype)
        rt.payload.copy_(torch.ones_like(rt.payload) * mask)
        for f in range(rt.num_f):
            rt.u64(rt.ret, 128 * (f % 4) + 32 * (f // 4)).copy_(gen)

    def replay(self) -> None:
        self.graph.replay()


class AclnnBackend:
    """Real aclnn op backend. Requires binding glue module exposing call(sym, tensors...)."""

    def __init__(self, rt: CamV2Runtime, lib: LoadedLib, variant: str) -> None:
        self.rt, self.lib, self.variant = rt, lib, variant
        self.glue = None
        try:
            self.glue = __import__(os.environ.get("AFD_CAM_V2_ACLNN_BINDINGS", "afd_cam_v2_aclnn_bindings"))
        except ImportError:
            pass
        if self.glue is None or not hasattr(self.glue, "call"):
            raise RealOpUnavailable(
                "aclnn binding glue not available; set AFD_CAM_V2_ACLNN_BINDINGS to a module exposing call()")
        prefix = "aclnnAfdAsyncDispatchSendV2" if variant == "legacy" else "aclnnAfdCamV2DispatchSendGraph"

    def replay(self) -> None:
        raise RealOpUnavailable("aclnn backend requires Wave B enablement")


# ---------------------------------------------------------- protocol model ----
class ProtocolModel:
    """Device-side mirror of the frozen lowering (cam_v2_graph_txn.hpp) used when the
    real aclnn backend is not wired. Every field write is an on-device tensor op so
    it can live inside a captured graph exactly like the kernel's lowering.
    """

    def __init__(self, rt: CamV2Runtime, mode: int = TXN_MODE_DA, reserved_rounds: int = 1,
                 round_tokens: int | None = None, advance_on_replay: bool = True) -> None:
        self.rt, self.mode, self.R = rt, mode, reserved_rounds
        self.round_tokens = round_tokens
        self.advance_on_replay = advance_on_replay  # False => legacy frozen behaviour
        rt.u64(rt.domain, 0).fill_(1)  # cam_v2_arm_issue_domain
        self.captured_base = None
        self._const = torch.ones((1,), dtype=torch.int64, device=rt.device)
        rt.tensors.append(self._const)

    def issue(self) -> None:
        """One DS issue: claim range from domain, fill cell, publish ready.generation."""
        rt, torch = self.rt, self.rt.torch
        nxt = rt.u64(rt.domain, 0)
        vt64 = rt.valid_tokens
        if self.mode == TXN_MODE_DA:
            rounds = torch.ones_like(nxt)
        else:  # cam_v2_pa_round_count: 0 tokens -> 1 round; else ceil(tokens / round_tokens)
            rounds = torch.where(vt64 == 0, torch.ones_like(nxt), 1 + (vt64 - 1) // self.round_tokens)
        ok = (vt64 <= rt.capacity) & (rounds <= self.R)
        zero = torch.zeros_like(nxt)
        base = torch.where(ok, nxt, zero)
        if not self.advance_on_replay:
            # Legacy V2: ready.generation is the captured (frozen) value.
            base = torch.where(ok, self._const, zero)
        nxt_new = torch.where(ok, nxt + rounds, nxt)
        rt.u64(rt.cell, 0).copy_(base)
        rt.u32(rt.cell, 8).copy_(torch.where(ok, PHASE_READY, PHASE_ERROR))
        rt.u32(rt.cell, 12).fill_(self.mode)
        rt.u32(rt.cell, 16).copy_(rounds.to(torch.int32))
        rt.u32(rt.cell, 20).fill_(1)
        rt.u32(rt.cell, 24).copy_(vt64.to(torch.int32))
        rt.u32(rt.cell, 28).copy_(torch.where(ok, ERR_NONE, ERR_TOKEN_OVERFLOW))
        rt.u64(rt.ready, 0).copy_(base)
        if self.advance_on_replay:
            rt.u64(rt.domain, 0).copy_(nxt_new)

    def freeze_capture(self) -> None:
        """Legacy: snapshot the live generation into the frozen constant used by issue()."""
        rt = self.rt
        rt.sync()
        self.captured_base = int(rt.u64(rt.domain, 0).item())
        self._const.fill_(self.captured_base)
        rt.u64(rt.domain, 0).fill_(self.captured_base + 1)

    # ---- CR completion (device-computed) ----------------------------------
    def cr_complete(self, expected_f: int) -> Any:
        """True iff every expected F sector (f < expected_f) equals ready.generation."""
        rt, torch = self.rt, self.rt.torch
        gen = rt.u64(rt.ready, 0)
        ok = torch.ones_like(gen)
        for f in range(expected_f):
            ok = ok & (rt.u64(rt.ret, 128 * (f % 4) + 32 * (f // 4)) == gen)
        return ok

    def cell_fields(self) -> dict[str, int]:
        rt = self.rt
        rt.sync()
        return {
            "base_generation": int(rt.u64(rt.cell, 0).item()),
            "phase": int(rt.u32(rt.cell, 8).item()),
            "mode": int(rt.u32(rt.cell, 12).item()),
            "reserved_rounds": int(rt.u32(rt.cell, 16).item()),
            "issued_round": int(rt.u32(rt.cell, 20).item()),
            "valid_tokens": int(rt.u32(rt.cell, 24).item()),
            "error": int(rt.u32(rt.cell, 28).item()),
            "next_generation": int(rt.u64(rt.domain, 0).item()),
            "ready_generation": int(rt.u64(rt.ready, 0).item()),
        }


class Peer:
    """One DS issue + device-only peer + record, replayable as a unit."""

    def __init__(self, rt: CamV2Runtime, model: ProtocolModel, num_f_expected: int, omit_last_f: bool = False) -> None:
        self.rt, self.model, self.expected_f = rt, model, num_f_expected
        self.peer = DeviceOnlyPeer(rt) if not omit_last_f else _PartialPeer(rt, num_f_expected)
        self.graph = rt.capture(self.step)

    def step(self) -> None:
        self.model.issue()
        self.peer._body()
        self.rt.record_gen()

    def replay(self) -> None:
        self.graph.replay()


class _PartialPeer(DeviceOnlyPeer):
    """Negative-case peer: omits the LAST expected F sector."""

    def __init__(self, rt: CamV2Runtime, expected_f: int) -> None:
        self.rt, self.skip_last = rt, True
        self.expected = expected_f
        self.graph = rt.capture(self._body)

    def _body(self) -> None:
        rt = self.rt
        gen = rt.u64(rt.ready, 0)
        for f in range(self.expected - 1):
            rt.u64(rt.ret, 128 * (f % 4) + 32 * (f // 4)).copy_(gen)
