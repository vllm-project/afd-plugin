# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Shared launcher of the GPU prefill_decode_disaggregation recipes, on one
# host: NUM_PREFILL prefill `vllm serve` servers (NIXL KV producers), one decode
# Attention rank (the KV consumer) paired with one FFN rank, and vLLM's NIXL
# proxy. The decode roles come from afd_colocation.sh, with its variables and
# FFN launch. A recipe also sets NUM_PREFILL and PREFILL_ARGS (the prefill
# servers' flags), sources this file and calls afd_disaggregation_serve "$@".
# STOP_TIMEOUT_S (default 60) bounds each stop step. See
# recipe/gpu/common/README.md.
# shellcheck disable=SC1091,SC2034  # afd_colocation.sh reads these variables

source "$(dirname "${BASH_SOURCE[0]}")/afd_colocation.sh"
PROXY_SERVER=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/tools/proxy_server.py
AFD_PORT=6269 FFN_MASTER_PORT=6270

# start LOG GPU [VAR=value]... COMMAND...: run COMMAND in its own session, so
# that Ctrl-C reaches only this script.
start() {
    local log=$1 gpu=$2
    shift 2
    if [[ -n ${AFD_DRY_RUN:-} ]]; then
        echo "${gpu:+CUDA_VISIBLE_DEVICES=$gpu }$(printf '%q ' "$@")> $log"
    else
        setsid env ${gpu:+"CUDA_VISIBLE_DEVICES=$gpu"} "$@" > "$log" 2>&1 &
    fi
}

# alive PID: whether the process or its process group still exists (a child
# that has not called setsid yet has no group of its own).
alive() { { kill -0 "$1" || kill -0 -- "-$1"; } 2> /dev/null; }

# stop SIGNAL PID...: send SIGNAL (0: none) to the started processes among
# PID..., then give them and their process groups up to STOP_TIMEOUT_S to exit.
stop() {
    local signal=$1 pid end=$((SECONDS + ${STOP_TIMEOUT_S:-60}))
    shift
    for pid; do [[ -z $pid ]] || kill "-$signal" "$pid"; done 2> /dev/null
    for pid; do
        while [[ -n $pid ]] && alive "$pid" && ((SECONDS < end)); do sleep 0.2; done
    done
}

# The stop order, on any exit, for the processes started so far. The FFN
# service stops on /stop and exits once Attention's workers have released the
# DeepEP lanes with it; a `vllm serve` FFN stops together with Attention. Then
# the prefill servers and the proxy. Any process group still alive after that,
# a child started but not yet recorded included, gets SIGTERM and then SIGKILL,
# which the script reports and exits 1 for.
afd_disaggregation_stop() {
    local children pid killed=()
    local -A left=()
    trap '' HUP INT TERM
    if [[ $FFN_LAUNCH == faas ]]; then
        [[ -z $FFN_PID ]] || curl -s -m 10 -X POST "http://127.0.0.1:$FFN_PORT/stop" > /dev/null
        stop TERM "$ATTN_PID"
        stop 0 "$FFN_PID"
    else
        stop TERM "$ATTN_PID" "$FFN_PID"
    fi
    stop TERM "${PREFILL_PIDS[@]}"
    stop TERM "$PROXY_PID"
    mapfile -t children < <(jobs -p)
    for pid in "${children[@]}" "$ATTN_PID" "$FFN_PID" "${PREFILL_PIDS[@]}" "$PROXY_PID"; do
        [[ -n $pid ]] && alive "$pid" && left[$pid]=1
    done
    stop TERM "${!left[@]}"
    for pid in "${!left[@]}"; do
        alive "$pid" && killed+=("$pid") && { kill -KILL "$pid"; kill -KILL -- "-$pid"; } 2> /dev/null
    done
    if ((${#killed[@]})); then
        echo "afd_disaggregation: sent SIGKILL to the process groups of ${killed[*]}" >&2
        exit 1
    fi
}

afd_disaggregation_serve() {
    export UCX_TLS=cuda_ipc,cuda_copy,tcp VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
    local i P=$NUM_PREFILL hosts=() ports=()
    if [[ ! $P =~ ^[1-9][0-9]*$ ]]; then
        echo "NUM_PREFILL must be a positive whole number, got '$P'" >&2
        exit 1
    fi
    # Process i of (prefill servers, Attention, FFN) runs on GPU i with HTTP
    # port 18301 + i and NIXL side channel 5601 + i; the proxy takes the next
    # port. The decode pair is a one-pod 1A1F.
    LAYOUT=1A1F POD=AFD_0 ATTN_TP=1 FFN_TP=1 ATTN_PORT=$((18301 + P)) FFN_PORT=$((18302 + P))
    afd_colocation_commands "$@"
    # Attention alone holds KV cache, so it is the only NIXL consumer.
    ATTN_CMD+=(--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}')
    # Set as each process starts, so the stop sees only started ones.
    ATTN_PID='' FFN_PID='' PROXY_PID='' PREFILL_PIDS=()
    if [[ -z ${AFD_DRY_RUN:-} ]]; then
        trap afd_disaggregation_stop EXIT
        trap 'exit 130' INT  # bash would exit 0 on SIGINT
    fi

    for ((i = 0; i < P; i++)); do
        start "afd_prefill$i.log" "$i" VLLM_NIXL_SIDE_CHANNEL_PORT=$((5601 + i)) \
            VLLM_ENABLE_V1_MULTIPROCESSING=1 vllm serve "$MODEL_PATH" --host "${SERVE_HOST:-127.0.0.1}" \
            --port $((18301 + i)) --tensor-parallel-size 1 --data-parallel-size 1 \
            --enable-expert-parallel --enforce-eager "${PREFILL_ARGS[@]}" \
            --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
        PREFILL_PIDS+=("$!") hosts+=(127.0.0.1) ports+=($((18301 + i)))
    done
    start ffn.log $((P + 1)) "${FFN_CMD[@]}"
    FFN_PID=$!
    start attn.log "$P" VLLM_NIXL_SIDE_CHANNEL_PORT=$((5601 + P)) "${ATTN_CMD[@]}"
    ATTN_PID=$!
    start proxy.log "" python3 "$PROXY_SERVER" --host "${SERVE_HOST:-127.0.0.1}" --port $((18303 + P)) \
        --prefiller-hosts "${hosts[@]}" --prefiller-ports "${ports[@]}" \
        --decoder-hosts 127.0.0.1 --decoder-ports "$ATTN_PORT"
    PROXY_PID=$!
    # The first process to exit ends the deployment.
    [[ -n ${AFD_DRY_RUN:-} ]] || wait -n
}
