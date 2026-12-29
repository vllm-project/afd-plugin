#!/bin/bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

# Build a self-contained benchmark copy. Never replace the normal 4096-row extension.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
target=$(mktemp -d "$PWD/build/bs.XXXXXXXX")
echo "BS_BUILD=$target"
cp -R csrc third-party setup.py env.sh build_async.sh "$target/"
mkdir "$target/afd_deep_gemm"
cp -R afd_deep_gemm/{__init__.py,include,mega} "$target/afd_deep_gemm/"
cd "$target"
sed -i 's/kCapacity = 4096;/kCapacity = 65536;/' afd_deep_gemm/include/deep_gemm/layout/async_capacity.hpp
grep -q 'kCapacity = 65536;' afd_deep_gemm/include/deep_gemm/layout/async_capacity.hpp
bash build_async.sh 2>&1 | tee offline.log
set +u
# shellcheck source=/dev/null
source ./env.sh
set -u
export DG_JIT_CACHE_DIR
DG_JIT_CACHE_DIR=$(sed -n 's/^OFFLINE_CACHE=//p' offline.log)
test -d "$DG_JIT_CACHE_DIR"
python3 -B - <<'PY'
import torch
import afd_deep_gemm as dg
cap = dg._C._async_dims[3]
assert cap == 65536
for n in (0, 4096, cap-1, cap, cap*4):
    assert dg._C._async_ticket(7,39,n) == (7 << 32) | (39 << 19) | n
assert not torch.npu.is_initialized()
print("BS_BUILD_OK", cap, dg._C._async_workspace_bytes)
PY
