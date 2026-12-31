#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Probe the installed CAM V2 wheel without opening a device.

Set AFD_CAM_V2_OPAPI_LIB_PATH to the matching provider and run this file.
Each probe needs a new process because the binding caches its handle.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

_MARKERS = ("AfdCamV2LogicalExpertsAbi1", "AfdCamV2RoleTableAbi2")
_SYMBOLS = tuple(
    f"aclnnAfdAsync{op}V2{suffix}"
    for op in ("DispatchSend", "DispatchRecv", "CombineSend", "CombineRecv")
    for suffix in ("", "GetWorkspaceSize")
)


def _probe(expected_error: str) -> None:
    import torch
    import torch_npu  # noqa: F401

    from afd_plugin import _C_ascend
    from afd_plugin.compat.npu.ops import ensure_afd_async_ops_available

    assert not torch.npu.is_initialized()
    try:
        ensure_afd_async_ops_available(cam_v2=True)
    except RuntimeError as exc:
        if not expected_error or expected_error not in str(exc):
            raise
    else:
        assert not expected_error, f"Unexpectedly accepted {expected_error}"
        resolved = _C_ascend.resolve_v2_operator_providers()
        assert set(resolved) == set(_SYMBOLS)
        provider = os.environ["AFD_CAM_V2_OPAPI_LIB_PATH"]
        assert all(os.path.samefile(path, provider) for path in resolved.values())
    assert not torch.npu.is_initialized()


def _check(path: Path, error: str = "") -> None:
    env = dict(os.environ, AFD_CAM_V2_OPAPI_LIB_PATH=str(path))
    subprocess.run([sys.executable, __file__, error], check=True, env=env)
    print("PASS", error or "all eight operator and workspace entries")


def main() -> None:
    provider = Path(os.environ["AFD_CAM_V2_OPAPI_LIB_PATH"]).resolve(strict=True)
    _check(provider)
    with tempfile.TemporaryDirectory() as tmp:
        # Make the real provider a dependency. Even a non-null dlsym result
        # for an omitted export must not be accepted from that dependency.
        stub = Path(tmp) / "incomplete.so"
        # The packaged library may retain the original SONAME after renaming.
        # Resolve that dependency in the probe directory, never a system OPP.
        (Path(tmp) / "libcust_opapi.so").symlink_to(provider)
        for missing in (*_MARKERS, *_SYMBOLS[:2]):
            code = "\n".join(
                f"void {symbol}(void) {{}}"
                for symbol in (*_MARKERS, *_SYMBOLS)
                if symbol != missing
            )
            subprocess.run(
                [
                    "cc",
                    "-shared",
                    "-fPIC",
                    "-x",
                    "c",
                    "-",
                    "-x",
                    "none",
                    "-Wl,--no-as-needed",
                    "-Wl,-rpath,$ORIGIN",
                    str(provider),
                    "-o",
                    str(stub),
                ],
                input=code,
                text=True,
                check=True,
            )
            error = "matching logical-expert OPP" if missing in _MARKERS else missing
            _check(stub, error)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        _probe(sys.argv[1])
    else:
        main()
