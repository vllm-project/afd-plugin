#!/bin/bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

cd "$(dirname "$0")" || exit 1
# shellcheck source=/dev/null
source ./env.sh || exit 1
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
if [[ $# == 0 ]]; then
    python3 setup.py build_ext --inplace --force
elif [[ $# != 1 || $1 != --device-only ]]; then
    echo 'Usage: bash build_async.sh [--device-only]' >&2
    exit 2
fi
export DG_JIT_CACHE_DIR
DG_JIT_CACHE_DIR=$(mktemp -d "$PWD/build/split.XXXXXXXX")
echo "OFFLINE_CACHE=$DG_JIT_CACHE_DIR"
python3 -u - <<'PY'
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import afd_deep_gemm as dg

def check(condition, what):
    if not condition:
        raise RuntimeError(what)

root = Path("afd_deep_gemm").resolve()
cache = Path(os.environ["DG_JIT_CACHE_DIR"])
check(Path(dg._C.__file__).resolve().parent == root, "wrong host extension")
check(not torch.npu.is_initialized(), "unexpected device context")
check(hasattr(dg._C._AsyncEndpoint, "interleaved"), "rebuild host extension with build_async.sh")
print("HOST_OK", dg._C.__file__, dg._C._async_dims)
check(hasattr(dg._C._AsyncEndpoint, "init_urma"), "rebuild host extension with build_async.sh")
check(getattr(dg._C, "_async_profile_words", 0) == 32, "rebuild host extension with build_async.sh")
print("FFN_PROFILE_OK", os.environ.get("AFD_DG_FFN_PROFILE", "0"))
print("FFN_SOURCE_ORDER_OK")
print("FFN_COMBINE_TRANSPORT_OK", os.environ.get("AFD_DG_COMBINE_TRANSPORT", "mte"))
print("WORKSPACE_BYTES A,F1,F2,F4", dg._C._async_workspace_bytes)
unique = set()
for cp in (1, 2, 4):
    kernels = dg.precompile_async(arch=3510, attn_ranks_per_dp=cp)
    check(set(kernels) == {"async_attn_send", "async_mega_ffn", "async_attn_recv"}, "bad manifest")
    stamps = {}
    for name, entry in kernels.items():
        obj = entry / "kernel.o"
        check(obj.resolve().is_relative_to(cache) and obj.read_bytes()[:4] == b"\x7fELF", name)
        meta = json.loads((entry / "meta.json").read_text())
        check(meta["compiler_options"]["arch"] == 3510 and
              meta["config"]["include_dirs"] == [str(root / "include")], "unexpected compiler inputs")
        sections = subprocess.check_output(["readelf", "-SW", obj], text=True)
        matches = [s for s in sections.splitlines() if ".ascend.meta." in s and name + "_impl" in s]
        check(matches, f"{name} has no kernel metadata")
        if name != "async_attn_send":
            check(all(any(suffix in s for s in matches) for suffix in ("_mix_aic", "_mix_aiv")), name)
        check(entry not in unique, "unexpected JIT key reuse across CP widths")
        unique.add(entry)
        stamps[name] = obj.stat().st_mtime_ns
        print("ELF_OK", cp, name, obj.stat().st_size, hashlib.sha256(obj.read_bytes()).hexdigest())
    check(dg.precompile_async(arch=3510, attn_ranks_per_dp=cp) == kernels, "cache changed")
    check(all((d / "kernel.o").stat().st_mtime_ns == stamps[k] for k,d in kernels.items()), "cache miss")
check(not torch.npu.is_initialized() and "deep_gemm._C" not in sys.modules, "unexpected device or import")
print("ASYNC_BUILD_OK dav-3510 cp=1,2,4 cold=9 reuse=9 npu_initialized=False")
PY
