#!/bin/bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

cd "$(dirname "$0")" || exit 1
# shellcheck source=/dev/null
source ./env.sh || exit 1
set -euo pipefail
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
# Keep NPU event records ordered with direct ACL launches in the same stream.
export TASK_QUEUE_ENABLE=0
export AFD_DG_FFN_PROFILE="${AFD_DG_FFN_PROFILE:-0}"
mkdir -p build
run=$(mktemp -d "$PWD/build/ready.XXXXXXXX")
echo "RUN_DIR=$run"
if [[ -n "${EQUAL_REFERENCE+x}" ]]; then
    ref="$EQUAL_REFERENCE"
else
    ref="$run"
    DG_JIT_CACHE_DIR="$run/image_jit:/opt/deep-build-cache/dg_jit" \
        python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
        compare_equal.py native "$run" "$ref" 2>&1 | tee "$run/native.log"
fi
export DG_JIT_CACHE_DIR="${CP_JIT_CACHE:-$run/split_jit}"
python3 -u -c 'import afd_deep_gemm as dg; print("CP4", dg.precompile_async(arch=3510, attn_ranks_per_dp=4))'
python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
    measure_ready.py worker "$run" "$ref" "$@" 2>&1 | tee "$run/worker.log"
python3 measure_ready.py summary "$run" "$ref" "$@" | tee "$run/summary.log"
