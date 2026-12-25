# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Shared launcher of the GPU prefill_decode_colocation recipes: placement
# (LAYOUT/POD -> devices and DP flags), the AFD config, the Attention
# `vllm serve` and the FFN. The FFN runs as the standalone FFN service under
# torchrun (FFN_LAUNCH=faas, the DeepEPM2NAFDConnector default) or as
# `vllm serve` (FFN_LAUNCH=worker). A recipe sets the variables below, sources
# this file and calls afd_colocation_serve "$@". See recipe/gpu/common/README.md.
# afd_disaggregation.sh builds its decode roles with afd_colocation_commands.
#
# Set by the recipe:
#   MODEL_PATH, AFD_CONNECTOR, LAYOUT   model, connector class, default layout
#   MODE                                graph (FULL_DECODE_ONLY CUDA graphs of
#                                       CUDAGRAPH_CAPTURE_SIZES) or eager
#   SERVE_ARGS                          array of model/tuning flags, both roles
#                                       (the FFN service gets no request shaping)
#   CONNECTOR_CONFIG                    optional connector_extra_config members
# Run settings (environment): POD, ATTN_TP, FFN_TP, FFN_LAUNCH, VLLM_ARGS,
#   ATTN_ARGS, FFN_ARGS, M2N_EXTRA_CONFIG, DECODE_BENCH, AFD_REPO, HEAD_HOST,
#   ATTN_HEAD_HOST, FFN_HEAD_HOST, SERVE_HOST, FFN_STATUS_HOST, AFD_DRY_RUN.

ATTN_PORT=18000 FFN_PORT=18001 AFD_PORT=6239 ATTN_DP_RPC_PORT=13345 FFN_DP_RPC_PORT=13355
# The FFN service's torchrun (F-only) world meets next to the AFD rendezvous.
FFN_MASTER_PORT=$((AFD_PORT + 1))
# A stopping FFN service releases its DeepEP lanes together with Attention's
# workers; without a shutdown timeout vLLM kills those workers at once.
ATTN_SHUTDOWN_TIMEOUT_S=10

# role_dp TP DP_HOST DP_RPC_PORT <ranks per pod>... -> TOTAL, this pod's DP
# flags in DP, and in NODES and NODE_RANK the role's pod count and this pod's
# index among them. A role spread over pods is led by its first pod; the
# others run headless from their start rank (the leader must omit it, or vLLM
# selects hybrid load balancing and rejects the headless peers).
role_dp() {
    local tp=$1 host=$2 port=$3 i pods=0 start=0 lead=-1 before=0
    shift 3
    local n=("$@")
    TOTAL=0
    for i in "${!n[@]}"; do
        ((n[i])) || continue
        ((n[i] % tp)) && { echo "TP $tp does not divide ${n[i]} ranks on pod $i" >&2; exit 1; }
        ((lead < 0)) && lead=$i
        ((i < K)) && start=$((start + n[i])) before=$((before + 1))
        pods=$((pods + 1)) TOTAL=$((TOTAL + n[i]))
    done
    NODES=$pods NODE_RANK=$before
    DP=(--tensor-parallel-size "$tp" --data-parallel-size $((TOTAL / tp)))
    ((pods > 1)) && DP+=(--data-parallel-size-local $((n[K] / tp))
        --data-parallel-address "$host" --data-parallel-rpc-port "$port")
    ((pods > 1 && K != lead)) && DP+=(--headless --data-parallel-start-rank $((start / tp)))
    return 0
}

afd_json() {  # The AFD rendezvous runs on the pod that holds FFN rank 0.
    cat <<JSON
{"afd": {"role": "$1", "connector": "${AFD_CONNECTOR}",
 "host": "${FFN_HEAD_HOST:-${HEAD_HOST:-vllm-ffn-p2p-service}}", "port": ${AFD_PORT},
 "num_attention_ranks": ${NUM_ATTN}, "num_ffn_ranks": ${NUM_FFN},
 "compute_gate_on_attention": ${GATE_ON_ATTENTION}, "afd_process_group_timeout_s": 3600${CONNECTOR_CONFIG}}}
JSON
}

# service_flags <flag>... -> FLAGS: the flags without Attention's request
# shaping (--max-num-seqs, --max-num-batched-tokens, --max-model-len). The FFN
# service plans every step and graph capture from Attention's control
# payloads, so, as in the E2E harness (tests/e2e/deployment.py), it gets none.
service_flags() {
    FLAGS=()
    while (($#)); do
        case $1 in
            --max-num-seqs|--max-num-batched-tokens|--max-model-len) shift ;;  # and its value
            --max-num-seqs=*|--max-num-batched-tokens=*|--max-model-len=*) ;;
            *) FLAGS+=("$1") ;;
        esac
        (($#)) && shift
    done
    return 0
}

# launch LOG FIRST_GPU NUM_GPUS <command>...
launch() {
    local log=$1 devices
    devices=$(seq "$2" $(($2 + $3 - 1)) | paste -sd, -)
    shift 3
    if [[ -n ${AFD_DRY_RUN:-} ]]; then
        echo "CUDA_VISIBLE_DEVICES=$devices $(printf '%q ' "$@")> $log"
    else
        CUDA_VISIBLE_DEVICES=$devices "$@" > "$log" 2>&1 &
        SERVER_PIDS+=($!)
    fi
}

# wait_servers PID...: wait for every server of this pod and return the first
# failure's exit status. A server that fails takes the others down: they would
# wait for it forever. One that exits with 0 was stopped on purpose, and the
# others keep running until they are stopped too. It polls, because `wait -n`
# needs bash 4.3 and a trapped signal ends `wait` early.
wait_servers() {
    local pid status failed=0 running=("$@") left
    while ((${#running[@]})); do
        left=()
        for pid in "${running[@]}"; do
            if kill -0 "$pid" 2> /dev/null; then
                left+=("$pid")
                continue
            fi
            status=0
            wait "$pid" || status=$?
            ((status == 0 || failed)) && continue
            failed=$status
            echo "server process $pid failed with status $status; stopping this pod" >&2
            kill -TERM "$@" 2> /dev/null
        done
        running=("${left[@]}")
        ((${#running[@]})) && sleep 1
    done
    return "$failed"
}

# afd_colocation_commands "$@" -> FFN_CMD and ATTN_CMD, this pod's commands.
afd_colocation_commands() {
    export VLLM_USE_V2_MODEL_RUNNER=1
    local p
    case ${MODE:-} in
        graph) MODE_ARGS=(--max-cudagraph-capture-size "${CUDAGRAPH_CAPTURE_SIZES##*,}"
                          --compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": [${CUDAGRAPH_CAPTURE_SIZES}]}")
               # The FFN service captures the sizes Attention's payloads ask for.
               SERVICE_MODE_ARGS=(--compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\"}") ;;
        eager) MODE_ARGS=(--enforce-eager) SERVICE_MODE_ARGS=(--enforce-eager) ;;
        *) echo "MODE must be graph or eager, got '${MODE:-}'" >&2; exit 1 ;;
    esac

    GATE_ON_ATTENTION=true
    CONNECTOR_CONFIG=${CONNECTOR_CONFIG:-}${M2N_EXTRA_CONFIG:+${CONNECTOR_CONFIG:+, }$M2N_EXTRA_CONFIG}
    # P2P routes on the FFN and takes no connector_extra_config.
    [[ $AFD_CONNECTOR == P2pNcclAFDConnector ]] && GATE_ON_ATTENTION=false CONNECTOR_CONFIG=
    [[ -n $CONNECTOR_CONFIG ]] && CONNECTOR_CONFIG=", \"connector_extra_config\": {${CONNECTOR_CONFIG}}"

    # The FFN service runs DeepEPM2NAFDConnector at FFN TP 1, so that is its
    # default; any other connector keeps `vllm serve`.
    local default_launch=worker
    [[ $AFD_CONNECTOR == DeepEPM2NAFDConnector ]] && default_launch=faas
    FFN_LAUNCH=${FFN_LAUNCH:-$default_launch}
    case $FFN_LAUNCH in
        worker) ;;
        faas) if [[ $AFD_CONNECTOR != DeepEPM2NAFDConnector ]] || ((${FFN_TP:-1} != 1)); then
                  echo "FFN_LAUNCH=faas (the FFN service) needs DeepEPM2NAFDConnector and" \
                       "FFN_TP=1, got $AFD_CONNECTOR and FFN_TP=${FFN_TP:-1}" >&2
                  exit 1
              fi ;;
        *) echo "FFN_LAUNCH must be faas or worker, got '$FFN_LAUNCH'" >&2; exit 1 ;;
    esac

    IFS=, read -ra PODS <<<"$LAYOUT"
    K=${POD:-AFD_0} && K=${K#AFD_}
    if [[ ! $LAYOUT =~ ^[0-9]+A[0-9]+F(,[0-9]+A[0-9]+F)*$ || ! $K =~ ^[0-9]+$ ]] || ((K >= ${#PODS[@]})); then
        echo "need LAYOUT=<a>A<f>F[,...] and POD=AFD_<k> in it: LAYOUT=$LAYOUT POD=${POD:-}" >&2
        exit 1
    fi
    NUM_A=() NUM_F=()
    for p in "${PODS[@]}"; do NUM_A+=("${p%%A*}") && p=${p#*A} && NUM_F+=("${p%F}"); done
    ((${#PODS[@]} > 1)) || HEAD_HOST=${HEAD_HOST:-127.0.0.1}

    # Extra `vllm serve` flags go last, so they override the defaults.
    read -ra ARGS <<<"${VLLM_ARGS:-}" && ARGS+=("$@")
    read -ra ATTN_EXTRA <<<"${ATTN_ARGS:-}"
    read -ra FFN_EXTRA <<<"${FFN_ARGS:-}"
    if [[ -n ${DECODE_BENCH:-} ]]; then  # tools/benchmarks is imported from the repository
        ATTN_EXTRA=(--kv-transfer-config "{\"kv_connector\": \"AFDDecodeBenchConnector\", \"kv_connector_module_path\": \"tools.benchmarks.decode_bench\", \"kv_role\": \"kv_both\", \"kv_connector_extra_config\": ${DECODE_BENCH}}" "${ATTN_EXTRA[@]}")
        export PYTHONPATH=${AFD_REPO:-$PWD}${PYTHONPATH:+:$PYTHONPATH}
    fi

    local ffn_host=${FFN_HEAD_HOST:-${HEAD_HOST:-vllm-ffn-dp-service}}
    role_dp "${FFN_TP:-1}" "$ffn_host" "$FFN_DP_RPC_PORT" "${NUM_F[@]}"
    FFN_DP=("${DP[@]}") NUM_FFN=$TOTAL FFN_NODES=$NODES FFN_NODE_RANK=$NODE_RANK
    role_dp "${ATTN_TP:-1}" "${ATTN_HEAD_HOST:-${HEAD_HOST:-vllm-attn-dp-service}}" "$ATTN_DP_RPC_PORT" "${NUM_A[@]}"
    ATTN_DP=("${DP[@]}") NUM_ATTN=$TOTAL

    # The roles can finish loading minutes apart, hence the 3600 s timeouts.
    BASE=(--enable-expert-parallel --trust-remote-code --cpu-distributed-timeout-seconds 3600)
    ENGINE=("${BASE[@]}" "${SERVE_ARGS[@]}" "${MODE_ARGS[@]}")
    COMMON=("${ENGINE[@]}" --host "${SERVE_HOST:-127.0.0.1}")

    local F=${NUM_F[K]} master=127.0.0.1
    ATTN_STOP=()
    if [[ $FFN_LAUNCH == faas ]]; then
        ATTN_STOP=(--shutdown-timeout "$ATTN_SHUTDOWN_TIMEOUT_S")
        # One torchrun node per pod with FFN GPUs; node 0 is the FFN head. The
        # service parses vLLM's engine flags and serves its management API
        # (/status, /ready, /health, /stop) on FFN_PORT + local rank. It stays
        # on loopback unless FFN_STATUS_HOST opts in: SERVE_HOST opens the API
        # servers to clients, and /stop stops the FFN.
        ((FFN_NODES > 1)) && master=$ffn_host
        # Attention's request shaping stays off the service; FFN_ARGS reach it
        # as given.
        service_flags "${BASE[@]}" "${SERVE_ARGS[@]}" "${SERVICE_MODE_ARGS[@]}"
        local service_engine=("${FLAGS[@]}")
        service_flags "${ARGS[@]}"
        local service_extra=("${FLAGS[@]}")
        FFN_CMD=(torchrun --nproc-per-node="$F" --nnodes="$FFN_NODES" --node-rank="$FFN_NODE_RANK"
                 --master-addr="$master" --master-port="$FFN_MASTER_PORT"
                 -m afd_plugin.ffn_faas serve "$MODEL_PATH" --backend gpu-deepep-m2n
                 --additional-config "$(afd_json ffn)" "${service_engine[@]}"
                 --status-host "${FFN_STATUS_HOST:-127.0.0.1}" --tensor-parallel-size 1
                 --data-parallel-size "$NUM_FFN" "${service_extra[@]}" "${FFN_EXTRA[@]}" --status-port "$FFN_PORT")
    else
        FFN_CMD=(vllm serve "$MODEL_PATH" --additional-config "$(afd_json ffn)"
                 "${COMMON[@]}" "${FFN_DP[@]}" "${ARGS[@]}" "${FFN_EXTRA[@]}" --port "$FFN_PORT")
    fi
    ATTN_CMD=(vllm serve "$MODEL_PATH" --additional-config "$(afd_json attention)"
              "${COMMON[@]}" "${ATTN_STOP[@]}" "${ATTN_DP[@]}" "${ARGS[@]}" "${ATTN_EXTRA[@]}" --port "$ATTN_PORT")
}

afd_colocation_serve() {
    afd_colocation_commands "$@"
    # FFN on this pod's GPUs [0, F), Attention on [F, F + A).
    local F=${NUM_F[K]} A=${NUM_A[K]}
    SERVER_PIDS=()
    ((F)) && launch ffn.log 0 "$F" "${FFN_CMD[@]}"
    ((A)) && launch attn.log "$F" "$A" "${ATTN_CMD[@]}"
    wait_servers "${SERVER_PIDS[@]}"
}
