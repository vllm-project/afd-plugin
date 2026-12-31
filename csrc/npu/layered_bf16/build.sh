#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

set -euo pipefail
cd "$(dirname "$0")"
out=../../../afd_plugin/_layered_bf16.so
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
c=$ASCEND_HOME_PATH
g=../ascend_kernels/grouped_matmul_layered
# Materialize the upstream kernel ABI normally emitted by CANN opbuild.
{ echo "struct GMMBaseParams {"; sed -n "/BEGIN_TILING_DATA_DEF(GMMBaseParams)/,/END_TILING_DATA_DEF/s/^TILING_DATA_FIELD_DEF(\([^,]*\), *\([^)]*\));.*/    \1 \2;/p" "$g/op_host/op_tiling/grouped_matmul_tiling.h"; echo "};"; } >"$tmp/afd_gmm_params.h"
# Same platform inputs as GMMCompileInfo, fixed at build for this A2 target.
cfg="$c/aarch64-linux/data/platform_config/Ascend910B3.ini"
for key in cube_core_cnt l0_a_size l0_b_size l0_c_size l1_size; do
    value=$(sed -n "s/^${key}=\([0-9]*\)$/\1/p" "$cfg")
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || exit 1
    echo "constexpr unsigned ${key} = $value;"
done >"$tmp/afd_platform.h"
bisheng -O2 -std=c++17 -fPIC -c -x asc --npu-arch=dav-2201 -I"$c/include" -I../ascend_kernels -I"$tmp" -I../ascend_kernels/utils/op_kernel -I"$g/op_kernel" layered.asc -o "$tmp/device.o"
build_id=$(cat "$tmp/device.o" bridge.cpp | sha256sum | cut -d" " -f1)
g++ "-DAFD_BUILD_ID=\"$build_id\"" -O2 -std=c++20 -fPIC -shared -I"$c/include" -I"$SP/torch/include" -I"$SP/torch/include/torch/csrc/api/include" -I"$SP/torch_npu/include" -I"$PYTHONHOME/include/python3.12" bridge.cpp "$tmp/device.o" -L"$c/lib64" -lascendc_runtime -lascendcl -lruntime -L"$SP/torch_npu/lib" -ltorch_npu -L"$SP/torch/lib" -lc10 -ltorch_cpu -o "$tmp/kernel.so"
mv "$tmp/kernel.so" "$out"
