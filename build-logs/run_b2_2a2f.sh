#!/bin/bash
# Gate B2: 2A2F registered-buffer roundtrip on real Ascend 950 cards.
# Run dir MUST be outside the worktree (pytest/torchrun pythonpath shadowing; bringup doc).
# Usage: bash run_b2_2a2f.sh <npu0> <npu1> <npu2> <npu3>   (default suggestion 1 3 4 6; avoid 2)
set -euo pipefail
W=/mnt/share/d00893600/afd-megaffn/vllm-034/work/afd-async-950-validation
RUNS=/mnt/share/d00893600/afd-megaffn/vllm-034/work/agentb-runs
COORD=/mnt/share/d00893600/afd-megaffn/vllm-034/work/NPU-COORDINATION.md
DEVS="${1:-1} ${2:-3} ${3:-4} ${4:-6}"
export PATH=/opt/openEuler/gcc-toolset-14/root/usr/bin:/usr/local/python3.12.13/bin:$PATH
source /usr/local/Ascend/cann-9.3.0/set_env.sh
# DeepEP/DeepJIT hardcode {HOME}/aarch64-linux/... and need bin/bisheng; the x86_64
# container satisfies them via the layout shim (symlinks to the real CANN tree).
export ASCEND_HOME_PATH=$W/deepep-src/cann-home
export HCCL_OP_EXPANSION_MODE=AIV
export SOC_VERSION=950
export EP_JIT_CACHE_DIR=/root/deepep-jit-cache
mkdir -p "$EP_JIT_CACHE_DIR"
export AFD_RESULTS=$RUNS/b2
run=$(mktemp -d "$AFD_RESULTS/afd_async.XXXXXX")
export ASCEND_PROCESS_LOG_PATH="$run/plog"
export ASCEND_WORK_PATH="$run"
export ASCEND_DUMP_PATH="$run/extra-info"
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$ASCEND_DUMP_PATH"
git -C "$W" archive HEAD tests | tar -x -C "$run"
cd "$run"
export ASCEND_RT_VISIBLE_DEVICES="$(echo $DEVS | tr ' ' ',')"
export VIRTUAL_ENV="$W/venv-py312"
export PATH="$VIRTUAL_ENV/bin:$PATH"
echo "=== B2 2A2F start $(date -Is) devices=$ASCEND_RT_VISIBLE_DEVICES run=$run ==="
echo "$(date -Is) AGENT-B claim 2A2F devices [$ASCEND_RT_VISIBLE_DEVICES] run=$run" >> "$COORD"
status=0
for rows in 1 65; do
  "$VIRTUAL_ENV/bin/python" -m torch.distributed.run --standalone --nproc-per-node=4 --log-dir "$run/small-$rows" --tee 3 \
    tests/npu/afd_async_roundtrip.py --profile small --rows "$rows" || { status=1; break; }
done
echo "$(date -Is) AGENT-B release 2A2F devices [$ASCEND_RT_VISIBLE_DEVICES] run=$run status=$status" >> "$COORD"
echo "=== B2 2A2F done $(date -Is) status=$status ==="
exit $status
