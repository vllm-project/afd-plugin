#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# A5 native MXFP4 DSV4 Flash: Attention DP4/TP1, FFN EP4, eager with DBO.
# Adapted from afdplugin-recipe's a5_megamoe_recipe and a5_prefill_ttft.
set -euo pipefail

case ${1:-} in
  --dry-run) DRY_RUN=1; shift ;;
  '') DRY_RUN=0 ;;
  *) echo "Usage: MODEL_PATH=... COMM_IP=... NIC_NAME=... bash $0 [--dry-run]" >&2; exit 2 ;;
esac
(( $# == 0 )) || { echo 'Unexpected arguments' >&2; exit 2; }
: "${MODEL_PATH:?Set MODEL_PATH to the native DeepSeek-V4-Flash checkpoint}"
: "${COMM_IP:?Set COMM_IP to this host communication IP}"
: "${NIC_NAME:?Set NIC_NAME to the interface owning COMM_IP}"
PYTHON=${PYTHON:-python3}
VLLM_BIN=${VLLM_BIN:-vllm}
ATTN_DEVICES=${ATTN_DEVICES:-0,1,2,3}
FFN_DEVICES=${FFN_DEVICES:-4,5,6,7}
ATTN_TP=${ATTN_TP:-1}
FLASHCOMM1=${FLASHCOMM1:-0}
DBO=${DBO:-1}
MODEL_NAME=${MODEL_NAME:-dsv4}
API_HOST=${API_HOST:-127.0.0.1}
ATTN_PORT=${ATTN_PORT:-8200}
FFN_PORT=${FFN_PORT:-8201}
AFD_PORT=${AFD_PORT:-6457}
ATTN_DP_RPC_PORT=${ATTN_DP_RPC_PORT:-12401}
FFN_DP_RPC_PORT=${FFN_DP_RPC_PORT:-12501}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-16384}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
MEMORY_UTILIZATION=${MEMORY_UTILIZATION:-0.7}
ENABLE_CPU_BINDING=${ENABLE_CPU_BINDING:-true}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-1800}
STOP_TIMEOUT=${STOP_TIMEOUT:-120}
LOG_DIR=${LOG_DIR:-/tmp/afd-mega-$(date +%Y%m%d-%H%M%S)-$$}

# Validate before arithmetic, JSON interpolation or starting either role.
"$PYTHON" - "$ATTN_DEVICES" "$FFN_DEVICES" "$ATTN_TP" "$FLASHCOMM1" "$DBO" \
  "$MAX_MODEL_LEN" "$MAX_BATCHED_TOKENS" "$MAX_NUM_SEQS" "$MEMORY_UTILIZATION" \
  "$ENABLE_CPU_BINDING" "$STARTUP_TIMEOUT" "$STOP_TIMEOUT" "$ATTN_PORT" \
  "$FFN_PORT" "$AFD_PORT" "$ATTN_DP_RPC_PORT" "$FFN_DP_RPC_PORT" <<'PY'
import math
import sys

a, f, tp, flash, dbo, context, batch, seqs, memory, binding, startup, stop, *ports = sys.argv[1:]
devices = a.split(',') + f.split(',')
if (len(a.split(',')) != 4 or len(f.split(',')) != 4
        or any(not x.isdecimal() or str(int(x)) != x for x in devices)
        or len(set(devices)) != 8):
    sys.exit('Use eight distinct physical NPU IDs, four per role')
if tp not in ('1', '2') or flash not in ('0', '1') or dbo not in ('0', '1'):
    sys.exit('ATTN_TP must be 1 or 2; FLASHCOMM1 and DBO must be 0 or 1')
if any(not x.isdecimal() or int(x) <= 0 or str(int(x)) != x
       for x in (context, batch, seqs, startup, stop)):
    sys.exit('Token budgets, sequence count and timeouts must be positive integers')
if int(batch) % int(tp) or int(seqs) > int(batch) or int(batch) < 8:
    sys.exit('Batch budget must be >= 8, >= MAX_NUM_SEQS and divisible by TP')
if not math.isfinite(float(memory)) or not 0 < float(memory) < 1:
    sys.exit('MEMORY_UTILIZATION must be between 0 and 1')
if binding not in ('true', 'false'):
    sys.exit('ENABLE_CPU_BINDING must be true or false')
if any(not x.isdecimal() or str(int(x)) != x or not 1024 <= int(x) <= 65535 for x in ports):
    sys.exit('Use unprivileged TCP ports in [1024, 65535]')
if len(set(map(int, ports))) != len(ports):
    sys.exit('API, AFD and role DP RPC ports must be distinct')
PY

export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export AFD_FORCE_SPAWN_MULTIPROCESSING=1
export VLLM_PLUGINS=ascend,afd
export HCCL_IF_IP="$COMM_IP" HCCL_SOCKET_IFNAME="$NIC_NAME"
export GLOO_SOCKET_IFNAME="$NIC_NAME" TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-60000-61000}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1200}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-2000}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1024} LCCL_BUFFER_SIZE=${LCCL_BUFFER_SIZE:-512}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE-AIV}
export VLLM_RPC_TIMEOUT=3600000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export OMP_PROC_BIND=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-10} TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_GLOBAL_LOG_LEVEL=3 ASCEND_SLOG_PRINT_TO_STDOUT=0

afd_config() {
  "$PYTHON" - "$1" "$COMM_IP" "$AFD_PORT" "$ATTN_TP" "$2" "$ENABLE_CPU_BINDING" <<'PY'
import json
import sys

role, host, port, tp, flash, binding = sys.argv[1:]
print(json.dumps({
    'enable_cpu_binding': binding == 'true', 'multistream_dsv4_dsa_overlap': False,
    'enable_fused_mc2': 0, 'enable_flashcomm1': flash == '1',
    'afd': {'role': role, 'connector': 'CAMAsyncMegaAFDConnector', 'async_dp': True,
            'host': host, 'port': int(port), 'num_attention_ranks': 4, 'num_ffn_ranks': 4,
            'compute_gate_on_attention': True,
            'connector_extra_config': {'attn_ranks_per_dp': int(tp)}}}))
PY
}

COMMON=(serve "$MODEL_PATH" --host "$API_HOST" --api-server-count 1
  --enable-expert-parallel --enforce-eager --seed 1024 --dtype bfloat16
  --max-model-len "$MAX_MODEL_LEN" --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
  --max-num-seqs "$MAX_NUM_SEQS" --block-size 128
  --gpu-memory-utilization "$MEMORY_UTILIZATION" --tokenizer-mode deepseek_v4
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}'
  --trust-remote-code --no-enable-prefix-caching --enable-chunked-prefill
  --shutdown-timeout 90)
ATTENTION=(env "ASCEND_RT_VISIBLE_DEVICES=$ATTN_DEVICES"
  "VLLM_ASCEND_ENABLE_FLASHCOMM1=$FLASHCOMM1" "$VLLM_BIN" "${COMMON[@]}"
  --port "$ATTN_PORT" --served-model-name "$MODEL_NAME"
  --data-parallel-size "$((4 / ATTN_TP))" --data-parallel-size-local "$((4 / ATTN_TP))"
  --data-parallel-address "$COMM_IP" --data-parallel-rpc-port "$ATTN_DP_RPC_PORT"
  --tensor-parallel-size "$ATTN_TP" --no-disable-hybrid-kv-cache-manager
  --tool-call-parser deepseek_v4 --enable-auto-tool-choice --reasoning-parser deepseek_v4
  --additional-config "$(afd_config attention "$FLASHCOMM1")")
if [[ $DBO == 1 ]]; then
  ATTENTION+=(--enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 8)
fi
FFN=(env "ASCEND_RT_VISIBLE_DEVICES=$FFN_DEVICES" VLLM_ASCEND_ENABLE_FLASHCOMM1=0
  "$VLLM_BIN" "${COMMON[@]}" --port "$FFN_PORT" --served-model-name "$MODEL_NAME-ffn"
  --data-parallel-size 4 --data-parallel-size-local 4 --tensor-parallel-size 1
  --data-parallel-address "$COMM_IP" --data-parallel-rpc-port "$FFN_DP_RPC_PORT"
  --additional-config "$(afd_config ffn 0)")

print_commands() {
  printf 'Attention: '; printf '%q ' "${ATTENTION[@]}"; printf '\n'
  printf 'FFN: '; printf '%q ' "${FFN[@]}"; printf '\n'
}
if (( DRY_RUN )); then print_commands; exit 0; fi
[[ -d $MODEL_PATH ]] || { echo "Checkpoint directory missing: $MODEL_PATH" >&2; exit 2; }
for executable in setsid curl "$VLLM_BIN"; do command -v "$executable" >/dev/null; done
"$PYTHON" - "$API_HOST" "$COMM_IP" "$ATTN_PORT" "$FFN_PORT" "$AFD_PORT" \
  "$ATTN_DP_RPC_PORT" "$FFN_DP_RPC_PORT" <<'PY'
import socket
import sys

api, comm, *ports = sys.argv[1:]
for index, port in enumerate(ports):
    with socket.socket() as sock:
        sock.bind((api if index < 2 else comm, int(port)))
PY
[[ ! -e $LOG_DIR ]] || { echo "Use a fresh LOG_DIR: $LOG_DIR" >&2; exit 2; }
mkdir -p "$LOG_DIR"
print_commands > "$LOG_DIR/commands.txt"
# CANN is initialized by the caller. The plugin loads its own bundled OPP.
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=60
pids=()
cleanup() {
  local pid remaining deadline=$((SECONDS + STOP_TIMEOUT))
  trap '' INT TERM
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  while (( SECONDS < deadline )); do
    remaining=0
    for pid in "${pids[@]}"; do
      if kill -0 -- "-$pid" 2>/dev/null; then remaining=1; fi
    done
    (( remaining )) || break
    sleep 1
  done
  for pid in "${pids[@]}"; do
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Submit both roles without waiting for either role's health: HCCL needs peers.
setsid --wait "${ATTENTION[@]}" > "$LOG_DIR/attention.log" 2>&1 &
pids+=("$!")
setsid --wait "${FFN[@]}" > "$LOG_DIR/ffn.log" 2>&1 &
pids+=("$!")
printf '%s\n' "${pids[@]}" > "$LOG_DIR/role-pids.txt"
printf '%s\n' "$$" > "$LOG_DIR/supervisor.pid"
echo "Submitted 4A4F; logs: $LOG_DIR; stop: kill -TERM $$"
deadline=$((SECONDS + STARTUP_TIMEOUT))
HEALTH_HOST=$API_HOST
[[ $HEALTH_HOST != 0.0.0.0 ]] || HEALTH_HOST=127.0.0.1
while ! curl --max-time 5 -fsS "http://$HEALTH_HOST:$ATTN_PORT/health" >/dev/null 2>&1; do
  for pid in "${pids[@]}"; do
    kill -0 "$pid" 2>/dev/null || { echo "Role exited; inspect $LOG_DIR" >&2; exit 1; }
  done
  (( SECONDS < deadline )) || { echo "Startup timed out; inspect $LOG_DIR" >&2; exit 1; }
  sleep 2
done
echo "Attention API ready at http://$HEALTH_HOST:$ATTN_PORT; run the README smoke request."
# Any role exit ends this deployment; keep the peer from waiting indefinitely.
while true; do
  for pid in "${pids[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "A role exited; stopping the peer. Logs: $LOG_DIR" >&2
      exit 1
    fi
  done
  sleep 2
done
