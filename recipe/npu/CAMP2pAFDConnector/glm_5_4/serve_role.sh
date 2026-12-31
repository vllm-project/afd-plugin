#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Shared launcher for one role of the GLM-5.4 two-node synchronous CAMP2P
# 8A8F deployment. Start serve_ffn.sh first, then serve_attention.sh.
set -euo pipefail

ROLE=${1:?Usage: serve_role.sh ffn|attention}
case "$ROLE" in
  ffn|attention) ;;
  *) echo "ROLE must be ffn or attention" >&2; exit 2 ;;
esac

: "${MODEL_PATH:?Set MODEL_PATH to the GLM-5.4 checkpoint}"
: "${F_HOST:?Set F_HOST to the FFN node address}"
: "${A_HOST:?Set A_HOST to the Attention node address}"
: "${HCCL_SOCKET_IFNAME:?Set HCCL_SOCKET_IFNAME to the HCCL interface name}"

DEVICES=${DEVICES:-0,1,2,3,4,5,6,7}
MODE=${MODE:-eager}
VLLM_BIN=${VLLM_BIN:-vllm}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm54}
F_API_PORT=${F_API_PORT:-18001}
A_API_PORT=${A_API_PORT:-18081}
AFD_PORT=${AFD_PORT:-6239}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-128}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-16384}

case "$DEVICES" in
  *,*,*,*,*,*,*,*) ;;
  *) echo "DEVICES must contain exactly eight comma-separated NPU IDs" >&2; exit 2 ;;
esac
case "$MODE" in
  eager|graph) ;;
  *) echo "MODE must be eager or graph" >&2; exit 2 ;;
esac

if [ "$ROLE" = ffn ]; then
  THIS_IP=$F_HOST
  API_PORT=$F_API_PORT
  MEMORY_UTILIZATION=${FFN_MEMORY_UTILIZATION:-0.985}
else
  THIS_IP=$A_HOST
  API_PORT=$A_API_PORT
  MEMORY_UTILIZATION=${ATTENTION_MEMORY_UTILIZATION:-0.5}
fi

export ASCEND_RT_VISIBLE_DEVICES="$DEVICES"
export VLLM_USE_V1=1
export VLLM_PLUGINS=ascend,ascend_model,afd
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export AFD_FORCE_SPAWN_MULTIPROCESSING=1
export HCCL_IF_IP="$THIS_IP"
export HCCL_SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
export TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}

AFD_CONFIG=$(printf '{"afd":{"role":"%s","connector":"CAMP2pAFDConnector","host":"%s","port":%s,"num_attention_ranks":8,"num_ffn_ranks":8}}' \
  "$ROLE" "$F_HOST" "$AFD_PORT")

CMD=(
  "$VLLM_BIN" serve "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0
  --port "$API_PORT"
  --data-parallel-size 8
  --tensor-parallel-size 1
  --enable-expert-parallel
  --enable-ep-weight-filter
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "$MEMORY_UTILIZATION"
  --no-enable-prefix-caching
  --trust-remote-code
  --additional-config "$AFD_CONFIG"
)

if [ "$ROLE" = attention ]; then
  CMD+=(--kv-cache-dtype fp8)
fi

if [ "$MODE" = graph ]; then
  CMD+=(--compilation-config '{"cudagraph_capture_sizes":[8,16,32,64,128],"cudagraph_mode":"FULL_DECODE_ONLY"}')
else
  CMD+=(--enforce-eager)
fi

exec "${CMD[@]}"
