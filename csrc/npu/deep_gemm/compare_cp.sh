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
mkdir -p build
run=$(mktemp -d "$PWD/build/cp.XXXXXXXX")
echo "RUN_DIR=$run"
if [[ -v EQUAL_REFERENCE ]]; then
    ref="$EQUAL_REFERENCE"
    echo "REUSE $ref"
else
    ref="$run"
    DG_JIT_CACHE_DIR="$run/image_jit:/opt/deep-build-cache/dg_jit" \
        python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
        compare_equal.py native "$run" "$ref" "$@" 2>&1 | tee "$run/native.log"
fi
export DG_JIT_CACHE_DIR="${CP_JIT_CACHE:-$run/split_jit}"
for cp in ${CP_WIDTHS:-1 2 4}; do
    case "$cp" in 1|2|4) ;; *) echo "Expected CP widths 1, 2 or 4" >&2; exit 2;; esac
    echo "START CP=$cp"
    mkdir "$run/cp$cp"
    python3 -u -c 'import sys, afd_deep_gemm as dg; print("JIT", dg.precompile_async(arch=3510,attn_ranks_per_dp=int(sys.argv[1])))' "$cp"
    python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
        compare_equal.py split "$run/cp$cp" "$ref" --cp "$cp" --paired "$@" 2>&1 | tee "$run/cp$cp/split.log"
    python3 compare_equal.py summary "$run/cp$cp" "$ref" --cp "$cp" --paired "$@" | tee "$run/cp$cp/report.log"
done
python3 - "$run" <<'PY'
from pathlib import Path
import sys, zipfile

base = Path(sys.argv[1])
with zipfile.ZipFile(base / "cp_metrics.zip", "w", zipfile.ZIP_DEFLATED) as out:
    for path in sorted(base.glob("cp*/equal_metrics.zip")):
        with zipfile.ZipFile(path) as src:
            for name in src.namelist():
                out.writestr(f"{path.parent.name}/{name}", src.read(name))
print("PASS CP", base / "cp_metrics.zip")
PY
