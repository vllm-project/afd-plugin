# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Shared launcher of the multi-pod GPU prefill/decode recipes: one role per
# pod, selected by ROLE:
#   prefill  a pod of a native `vllm serve` prefill instance (NIXL KV producer)
#   decode   a pod of a native `vllm serve` decode instance (NIXL KV consumer)
#   afd      a pod of an AFD decode (LAYOUT entry POD_INDEX), built by
#            afd_colocation.sh; Attention is the NIXL KV consumer, the FFN
#            holds no KV
#   proxy    vLLM's NIXL load-balance proxy (tools/proxy_server.py)
# A native instance is one engine over PODS_PER_INSTANCE pods of GPUS_PER_POD
# GPUs (DP x TP, expert parallel): pod 0 serves the API, the others run
# headless from their DP start rank. A recipe sets the variables below, sources
# this file and calls pd_multipod_serve "$@". See recipe/gpu/common/README.md.
#
# Set by the recipe:
#   MODEL_PATH, SERVED_MODEL_NAME  weights and the name clients send
#   PD_ROLES                       roles the recipe offers ("prefill decode proxy")
#   GPUS_PER_POD, PODS_PER_INSTANCE  native instance shape
#   ENGINE_ARGS                    array: flags of every native engine
#   PREFILL_ARGS / DECODE_ARGS     arrays: flags of one native role
#   DECODE_PORT                    port of the decoders the proxy sends to
#   PD_PREFILL_INSTANCES / PD_DECODE_INSTANCES  optional: the instance counts
#                                  the proxy requires in PREFILL_HOSTS / DECODE_HOSTS
#   for ROLE=afd: the afd_colocation.sh recipe variables (AFD_CONNECTOR,
#   LAYOUT, MODE, CUDAGRAPH_CAPTURE_SIZES, SERVE_ARGS, FFN_ARGS, ...)
# Run settings (environment): ROLE, POD_INDEX, TP, LEADER_HOST, NIXL_HOST,
#   UCX_TLS, PREFILL_HOSTS, DECODE_HOSTS, VLLM_ARGS, PROXY_ARGS, SERVE_HOST,
#   AFD_REPO, AFD_DRY_RUN, and afd_colocation.sh's settings for ROLE=afd.
# shellcheck disable=SC1091,SC2034  # afd_colocation.sh reads POD and the recipe's variables

PD_PREFILL_PORT=18301 PD_NATIVE_DECODE_PORT=18303 PD_PROXY_PORT=18305
PD_DP_RPC_PORT=13365 PD_NIXL_PORT=5601
PD_LIB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

pd_die() {
    echo "pd_multipod: $*" >&2
    exit 1
}

# pd_run LOG COMMAND...: run COMMAND with its output in LOG and wait for it,
# passing SIGTERM/SIGINT on, so that the pod stops when the process does and
# the process stops when the pod does. Prints the command under AFD_DRY_RUN.
pd_run() {
    local log=$1 pid rc=0
    shift
    if [[ -n ${AFD_DRY_RUN:-} ]]; then
        echo "$(printf '%q ' "$@")> $log"
        return 0
    fi
    "$@" > "$log" 2>&1 &
    pid=$!
    trap 'kill -TERM "$pid" 2> /dev/null' TERM INT
    wait "$pid" || rc=$?
    # A trapped signal ends the first wait early; wait for the process itself.
    while kill -0 "$pid" 2> /dev/null; do wait "$pid" || rc=$?; done
    return "$rc"
}

# pd_nixl_host -> NIXL_HOST: this pod's address as the KV peers reach it.
pd_nixl_host() {
    if [[ -z ${NIXL_HOST:-} && -z ${AFD_DRY_RUN:-} ]]; then
        NIXL_HOST=$(hostname -i 2> /dev/null | awk '{print $1}')
    fi
    NIXL_HOST=${NIXL_HOST:-pod-ip}
    [[ $NIXL_HOST == 127.* ]] && pd_die "NIXL_HOST is $NIXL_HOST; KV peers in other pods cannot reach it, set NIXL_HOST to the pod IP"
    return 0
}

# pd_dp_flags -> DP: this pod's parallelism flags within its native instance.
pd_dp_flags() {
    local tp=${TP:-1} g=$GPUS_PER_POD n=$PODS_PER_INSTANCE k=$POD_INDEX ranks
    [[ $g =~ ^[1-9][0-9]*$ && $n =~ ^[1-9][0-9]*$ ]] || pd_die "GPUS_PER_POD and PODS_PER_INSTANCE must be positive, got '$g' and '$n'"
    ((k < n)) || pd_die "POD_INDEX $k is outside an instance of $n pods"
    ((g % tp == 0)) || pd_die "TP $tp does not divide GPUS_PER_POD $g"
    ranks=$((g / tp))
    DP=(--tensor-parallel-size "$tp" --data-parallel-size $((n * ranks)))
    if ((n > 1)); then
        [[ -n ${LEADER_HOST:-} ]] || pd_die "an instance over $n pods needs LEADER_HOST, the address of its pod 0"
        DP+=(--data-parallel-size-local "$ranks" --data-parallel-address "$LEADER_HOST"
             --data-parallel-rpc-port "$PD_DP_RPC_PORT")
        # The leader must not get a start rank, or vLLM selects hybrid load
        # balancing and rejects the headless peers.
        ((k > 0)) && DP+=(--headless --data-parallel-start-rank $((k * ranks)))
    fi
    return 0
}

# pd_native_serve ROLE "$@": this pod of a native prefill or decode instance.
pd_native_serve() {
    local role=$1 port kv extra devices
    shift
    if [[ $role == prefill ]]; then
        port=$PD_PREFILL_PORT kv=kv_producer
        ROLE_ARGS=("${PREFILL_ARGS[@]}")
    else
        port=$PD_NATIVE_DECODE_PORT kv=kv_consumer
        ROLE_ARGS=("${DECODE_ARGS[@]}")
    fi
    pd_dp_flags
    read -ra extra <<< "${VLLM_ARGS:-}"
    devices=$(seq 0 $((GPUS_PER_POD - 1)) | paste -sd, -)
    # vLLM offsets the NIXL side-channel port by the DP rank.
    PD_ENV=(CUDA_VISIBLE_DEVICES="$devices" VLLM_USE_V2_MODEL_RUNNER=1
            VLLM_NIXL_SIDE_CHANNEL_HOST="$NIXL_HOST" VLLM_NIXL_SIDE_CHANNEL_PORT="$PD_NIXL_PORT")
    [[ -n ${UCX_TLS:-} ]] && PD_ENV+=(UCX_TLS="$UCX_TLS")
    pd_run "$role.log" env "${PD_ENV[@]}" vllm serve "$MODEL_PATH" --served-model-name "$SERVED_MODEL_NAME" \
        --enable-expert-parallel --trust-remote-code --cpu-distributed-timeout-seconds 3600 \
        "${ENGINE_ARGS[@]}" "${ROLE_ARGS[@]}" "${DP[@]}" \
        --kv-transfer-config "{\"kv_connector\": \"NixlConnector\", \"kv_role\": \"$kv\"}" \
        --host "${SERVE_HOST:-0.0.0.0}" --port "$port" "${extra[@]}" "$@"
}

# pd_afd_serve "$@": this pod's LAYOUT entry of an AFD decode. Attention gets
# the NIXL consumer config and the served model name; the FFN gets neither.
pd_afd_serve() {
    POD=AFD_$POD_INDEX SERVE_HOST=${SERVE_HOST:-0.0.0.0}
    export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST VLLM_NIXL_SIDE_CHANNEL_PORT=$PD_NIXL_PORT
    [[ -n ${UCX_TLS:-} ]] && export UCX_TLS
    # afd_colocation.sh splits ATTN_ARGS on whitespace: the JSON has no spaces.
    ATTN_ARGS="--served-model-name $SERVED_MODEL_NAME --kv-transfer-config {\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_consumer\"} ${ATTN_ARGS:-}"
    source "$PD_LIB_DIR/afd_colocation.sh"
    # Pass SIGTERM/SIGINT on to the servers, as pd_run does for one process:
    # afd_colocation_serve only waits, and a pod's PID 1 ignores an untrapped
    # TERM, so a restart would leave the old servers holding the GPUs.
    trap 'kill -TERM $(jobs -p) 2> /dev/null' TERM INT
    afd_colocation_serve "$@"
    # A trapped signal ends its wait early; wait for the servers themselves.
    while [[ -n $(jobs -pr) ]]; do wait; done
}

# pd_backends DEFAULT_PORT ENTRY... -> HOSTS, PORTS: proxy backends given as
# host or host:port.
pd_backends() {
    local default=$1 entry
    shift
    HOSTS=() PORTS=()
    for entry; do
        HOSTS+=("${entry%%:*}")
        if [[ $entry == *:* ]]; then PORTS+=("${entry##*:}"); else PORTS+=("$default"); fi
    done
}

# pd_require_count NAME VALUE COUNT ROLE: a recipe with a fixed instance count
# gets exactly that many leaders in NAME.
pd_require_count() {
    local name=$1 value=$2 count=$3 role=$4 entries
    [[ -z $count ]] && return 0
    read -ra entries <<< "$value"
    ((${#entries[@]} == count)) || pd_die "$name must list the $count $role instance leaders, got '$value'"
}

pd_proxy_serve() {
    local repo prefill_hosts prefill_ports extra entries
    repo=${AFD_REPO:-$(cd "$PD_LIB_DIR/../../.." && pwd)}
    : "${PREFILL_HOSTS:?set PREFILL_HOSTS to the prefill instance leaders}"
    : "${DECODE_HOSTS:?set DECODE_HOSTS to the decode instance leaders}"
    pd_require_count PREFILL_HOSTS "$PREFILL_HOSTS" "${PD_PREFILL_INSTANCES:-}" prefill
    pd_require_count DECODE_HOSTS "$DECODE_HOSTS" "${PD_DECODE_INSTANCES:-}" decode
    read -ra entries <<< "$PREFILL_HOSTS"
    pd_backends "$PD_PREFILL_PORT" "${entries[@]}"
    prefill_hosts=("${HOSTS[@]}") prefill_ports=("${PORTS[@]}")
    read -ra entries <<< "$DECODE_HOSTS"
    pd_backends "$DECODE_PORT" "${entries[@]}"
    read -ra extra <<< "${PROXY_ARGS:-}"
    pd_run proxy.log "${PYTHON:-python3}" "$repo/tools/proxy_server.py" \
        --host "${SERVE_HOST:-0.0.0.0}" --port "$PD_PROXY_PORT" \
        --prefiller-hosts "${prefill_hosts[@]}" --prefiller-ports "${prefill_ports[@]}" \
        --decoder-hosts "${HOSTS[@]}" --decoder-ports "${PORTS[@]}" "${extra[@]}"
}

pd_multipod_serve() {
    local role=${ROLE:-}
    [[ -n $role && " $PD_ROLES " == *" $role "* ]] || pd_die "ROLE must be one of: $PD_ROLES; got '$role'"
    POD_INDEX=${POD_INDEX:-0}
    [[ $POD_INDEX =~ ^[0-9]+$ ]] || pd_die "POD_INDEX must be a whole number, got '$POD_INDEX'"
    case $role in
        proxy) pd_proxy_serve ;;
        afd) pd_nixl_host && pd_afd_serve "$@" ;;
        prefill|decode) pd_nixl_host && pd_native_serve "$role" "$@" ;;
    esac
}
