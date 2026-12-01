#!/bin/bash
# Gate B3 (only if B2 passes and devices allow): DSv4-Flash 4A4F, rows 1/64/4096.
# Usage: bash run_b3_flash.sh <n0>..<n7>  (default 0 1 3 4 5 6 7 8-style set; avoid Agent A's and NPU 2)
set -euo pipefail
W=/mnt/share/d00893600/afd-megaffn/vllm-034/work/afd-async-950-validation
RUNS=/mnt/share/d00893600/afd-megaffn/vllm-034/work/agentb-runs
COORD=/mnt/share/d00893600/afd-megaffn/vllm-034/work/NPU-COORDINATION.md
DEVS="$@"
[ -z "$DEVS" ] && DEVS="0 1 3 4 5 6 7 8"
export PATH=/opt/openEuler/gcc-toolset-14/root/usr/bin:/usr/local/python3.12.13/bin:$PATH
source /usr/local/Ascend/cann-9.3.0/set_env.sh
export ASCEND_HOME_PATH=$W/deepep-src/cann-home
export HCCL_OP_EXPANSION_MODE=AIV
export SOC_VERSION=950
export EP_JIT_CACHE_DIR=/root/deepep-jit-cache
mkdir -p "$EP_JIT_CACHE_DIR"
export AFD_RESULTS=$RUNS/b3
run=$(mktemp -d "$AFD_RESULTS/afd_async.XXXXXX")
export ASCEND_PROCESS_LOG_PATH="$run/plog"; export ASCEND_WORK_PATH="$run"; export ASCEND_DUMP_PATH="$run/extra-info"
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$ASCEND_DUMP_PATH"
git -C "$W" archive HEAD tests | tar -x -C "$run"; cd "$run"
export ASCEND_RT_VISIBLE_DEVICES="$(echo $DEVS | tr ' ' ',')"
export VIRTUAL_ENV="$W/venv-py312"; export PATH="$VIRTUAL_ENV/bin:$PATH"
echo "=== B3 flash start $(date -Is) devices=$ASCEND_RT_VISIBLE_DEVICES run=$run ==="
echo "$(date -Is) AGENT-B claim 4A4F devices [$ASCEND_RT_VISIBLE_DEVICES] run=$run" >> "$COORD"
status=0
for rows in 1 64 4096; do
  "$VIRTUAL_ENV/bin/python" -m torch.distributed.run --standalone --nproc-per-node=8 --log-dir "$run/flash-$rows" --tee 3 \
    tests/npu/afd_async_roundtrip.py --profile dsv4-flash --rows "$rows" || { status=1; break; }
done
echo "$(date -Is) AGENT-B release 4A4F devices [$ASCEND_RT_VISIBLE_DEVICES] run=$run status=$status" >> "$COORD"
echo "=== B3 flash done $(date -Is) status=$status ==="
exit $status
