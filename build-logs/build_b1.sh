#!/bin/bash
# Gate B1 independent build: Python extensions + 950 kernels + OPP, in worktree only.
set -euo pipefail
W=/mnt/share/d00893600/afd-megaffn/vllm-034/work/afd-async-950-validation
cd "$W"
export PATH=/usr/local/python3.12.13/bin:$PATH
source /usr/local/Ascend/cann-9.3.0/set_env.sh
export SOC_VERSION=950
export AFD_BUILD_ASCEND_OPS=1
export AFD_BUILD_JOBS=8
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.3.0
# Keep CANN's own site-packages on PYTHONPATH (msopgen imports from there);
# only strip any PYTHONPATH inherited from this shell before sourcing set_env.
if [ -n "${INHERITED_PYTHONPATH:-}" ]; then export PYTHONPATH="$INHERITED_PYTHONPATH"; else unset PYTHONPATH; fi
source /usr/local/Ascend/cann-9.3.0/set_env.sh
echo "B1 PYTHONPATH=$PYTHONPATH"
echo "=== B1 build start $(date -Is) ==="
rm -rf dist build_ext_out
mkdir -p dist build_ext_out
export TMPDIR=$W/build_ext_out/tmp; mkdir -p "$TMPDIR"
python3 -m pip wheel --no-build-isolation --no-deps . -w dist 2>&1
echo "=== B1 build done $(date -Is) ==="
ls -la dist/
