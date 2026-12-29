#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Build portion of afd_va035_offline.sh at 74ce8f70. No vLLM startup.
set -euo pipefail
dg=$(cd "$(dirname "$0")" && pwd -P)
active="$dg/build/merged-current"
export AFD_DG_COMBINE_TRANSPORT="${AFD_DG_COMBINE_TRANSPORT:-urma}"
export AFD_DG_FFN_PROFILE="${AFD_DG_FFN_PROFILE:-0}"
max_mbt=${AFD_MAX_MBT:-8192}
if [[ ! $max_mbt =~ ^[1-9][0-9]{0,5}$ ]] || (( max_mbt > 131072 )); then
    echo "AFD_MAX_MBT must be in 1..131072" >&2
    exit 2
fi
# One physical row budget per slot, independent of the workload.
capacity=4096
while (( capacity * 2 < max_mbt )); do capacity=$((capacity * 2)); done
build_dir="$dg/build/merged-max$max_mbt"
mkdir -p "$build_dir"
target=$(mktemp -d "$build_dir/extension.XXXXXXXX")
cp -R "$dg"/{csrc,third-party,setup.py,env.sh,build_async.sh,LICENSE} "$target/"
mkdir "$target/afd_deep_gemm"
cp -R "$dg"/afd_deep_gemm/{__init__.py,include,mega} "$target/afd_deep_gemm/"
header="$target/afd_deep_gemm/include/deep_gemm/layout/async_capacity.hpp"
sed -i "s/kCapacity = 4096;/kCapacity = $capacity;/" "$header"
sed -i "s/kMaxMbt = 0;/kMaxMbt = $max_mbt;/" "$header"
grep -q "kMaxMbt = $max_mbt;" "$header"
grep -q "kCapacity = $capacity;" "$header"
bash "$target/build_async.sh" | tee "$target/offline.log"
grep -qx "FFN_COMBINE_TRANSPORT_OK $AFD_DG_COMBINE_TRANSPORT" "$target/offline.log"
grep -q '^ASYNC_BUILD_OK ' "$target/offline.log"
# Publish only a successful build. Each run pins one extension and JIT cache.
ln -s "$target" "$target/next"
mv -Tf "$target/next" "$active"
echo "BUILD_OK DG max_mbt=$max_mbt rows_per_slot=$capacity merge_capacity=8"
