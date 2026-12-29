#!/bin/bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

cd "$(dirname "$0")" || exit 1
# shellcheck source=/dev/null
source ./env.sh || exit 1
set -euo pipefail
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false PYTHONUNBUFFERED=1 TASK_QUEUE_ENABLE=0
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_BUFFSIZE=1600
unset HCCL_OP_EXPANSION_MODE ASCEND_LAUNCH_BLOCKING
test -n "${BS_BUILD:-}" || { echo 'Set BS_BUILD from build_sweep.sh'; exit 1; }
test -d "$BS_BUILD"
root=$(realpath "$BS_BUILD")
cache=$(sed -n 's/^OFFLINE_CACHE=//p' "$root/offline.log")
test -d "$cache"
run=$(mktemp -d "$PWD/build/sweep.XXXXXXXX")
echo "RUN_DIR=$run"
echo "BS_BUILD=$root"
export AFD_DG_SOURCE_ORDER="${AFD_DG_SOURCE_ORDER:-contiguous}"
export AFD_DG_COMBINE_TRANSPORT="${AFD_DG_COMBINE_TRANSPORT:-mte}"
export AFD_DG_FFN_PROFILE="${AFD_DG_FFN_PROFILE:-0}"
case "$AFD_DG_FFN_PROFILE" in
    0|1) ;;
    *) echo 'AFD_DG_FFN_PROFILE must be 0 or 1' >&2; exit 2 ;;
esac
grep -q '^FFN_PROFILE_OK ' "$root/offline.log" || {
    echo 'Rebuild BS_BUILD with build_sweep.sh for FFN pipeline support' >&2
    exit 1
}
echo "AFD_DG_FFN_PROFILE=$AFD_DG_FFN_PROFILE AFD_DG_SOURCE_ORDER=$AFD_DG_SOURCE_ORDER AFD_DG_COMBINE_TRANSPORT=$AFD_DG_COMBINE_TRANSPORT"
case "$AFD_DG_COMBINE_TRANSPORT" in
    mte|urma) ;;
    *) echo "Expected mte or urma" >&2; exit 2 ;;
esac
case "$AFD_DG_SOURCE_ORDER" in
    contiguous|interleaved) ;;
    *) echo "Expected contiguous or interleaved" >&2; exit 2 ;;
esac
grep -q '^FFN_COMBINE_TRANSPORT_OK ' "$root/offline.log" || {
    echo 'Rebuild BS_BUILD with build_sweep.sh for Combine transport support' >&2
    exit 1
}
for mode in ${BS_MODES:-ep4 ep8 cp4 cp2 cp1}; do
    procs=8
    if [[ "$mode" == ep4 ]]; then procs=4; fi
    if [[ "$mode" == ep* ]]; then
        export DG_JIT_CACHE_DIR="$run/image:/opt/deep-build-cache/dg_jit"
    else
        export DG_JIT_CACHE_DIR="$cache"
        # Resolve the selected JIT variant before starting any timed workers.
        (cd "$root" && python3 -c 'import sys, afd_deep_gemm as dg; print("JIT", dg.precompile_async(arch=3510, attn_ranks_per_dp=int(sys.argv[1])))' "${mode#cp}")
    fi
    echo "START $mode"
    python3 -m torch.distributed.run --standalone --nproc-per-node="$procs" sweep_bs.py "$mode" "$run" "$root" "$@" 2>&1 | tee "$run/$mode.log"
    python3 -m zipfile -c "$run/raw.zip" "$run"/??[1248]-*.json
    echo "DONE $mode"
done
echo "SWEEP_DONE $run"
