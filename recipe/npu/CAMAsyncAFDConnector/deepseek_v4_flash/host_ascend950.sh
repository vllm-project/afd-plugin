#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -euo pipefail

if [[ ${1:-} == --help || $# -eq 0 ]]; then
    echo 'Usage: AFD_CONTAINER=<name> bash host_ascend950.sh setup [installed|source|wheels]'
    echo '       AFD_CONTAINER=<name> bash host_ascend950.sh preflight|attention|hccl|roundtrip|model|all|qualify'
    echo 'Create the named container with container_ascend950.sh --detach NAME.'
    echo 'qualify runs the staged checks followed by two fresh eight-device model tests.'
    exit 0
fi
stage=$1
shift
case "$stage" in
    setup) [[ $# -le 1 ]] || exit 2 ;;
    preflight|attention|hccl|roundtrip|model|all|qualify) [[ $# -eq 0 ]] || exit 2 ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
: "${AFD_CONTAINER:?select the named board container}"
if [[ -n ${AFD_DOCKER_HOST:-} ]]; then export DOCKER_HOST="$AFD_DOCKER_HOST"; fi
repo=/workspace/afd-plugin
recipe=recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash
work=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/work/afd"}}{{.Source}}{{end}}{{end}}' "$AFD_CONTAINER")
[[ $work == /* && $work != / ]] || { echo "Container needs a dedicated host workspace mounted at /work/afd" >&2; exit 2; }
if [[ -n ${AFD_WORK:-} && $(realpath -- "$AFD_WORK") != "$work" ]]; then
    echo "Container uses $work; AFD_WORK is $AFD_WORK" >&2; exit 2
fi
local_commit=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse HEAD)
container_commit=$(docker exec "$AFD_CONTAINER" git -C "$repo" rev-parse HEAD)
[[ $container_commit == "$local_commit" ]] || { echo "Container checkout $container_commit differs from host $local_commit" >&2; exit 2; }

env_args=()
if [[ $stage == setup ]]; then
    for key in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
        if [[ -n ${!key:-} ]]; then env_args+=(-e "$key"); fi
    done
fi
for key in AFD_INSTALL_BUILD_DEPS AFD_ASYNC_VLLM_WHEEL_SHA256 AFD_ASYNC_VLLM_ASCEND_WHEEL_SHA256 \
           DEEPEP_WHEEL_SHA256 AFD_PLUGIN_WHEEL_SHA256 AFD_NPU_E2E_STARTUP_TIMEOUT \
           HCCL_IF_IP HCCL_SOCKET_IFNAME AFD_NPU_DSV4_E2E_API_PORT AFD_NPU_DSV4_E2E_AFD_PORT; do
    if [[ -n ${!key:-} ]]; then env_args+=(-e "$key"); fi
done
for key in VLLM_SOURCE VLLM_ASCEND_SOURCE DEEPEP_SOURCE DEEPJIT_SOURCE VLLM_WHEEL VLLM_ASCEND_WHEEL \
           DEEPEP_WHEEL AFD_PLUGIN_WHEEL AFD_WHEELHOUSE AFD_RUNTIME_REQUIREMENTS; do
    value=${!key:-}
    [[ -n $value ]] || continue
    case "$value" in "$work") value=/work/afd;; "$work"/*) value=/work/afd/${value#"$work/"};; esac
    env_args+=(-e "$key=$value")
done
inside=(docker exec -w "$repo" "${env_args[@]}" "$AFD_CONTAINER" bash)
if [[ $stage == setup ]]; then exec "${inside[@]}" "$recipe/setup_ascend950.sh" "${1:-installed}"; fi
if [[ $stage == preflight ]]; then exec "${inside[@]}" "$recipe/run_ascend950.sh" preflight; fi

ids=$(docker exec "$AFD_CONTAINER" printenv AFD_E2E_DEVICES)
[[ $ids =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Invalid container device list: $ids" >&2; exit 2; }
IFS=, read -r -a allocated <<< "$ids"
if [[ $stage == qualify && ${#allocated[@]} != 8 ]]; then
    echo "qualify needs eight allocated devices; found $ids" >&2; exit 2
fi

check_idle() {
    case "${AFD_CHECK_IDLE:-1}" in
        0) echo 'Using the host scheduler allocation; per-device process check disabled'; return ;;
        1) ;;
        *) echo 'AFD_CHECK_IDLE must be 0 or 1' >&2; return 2 ;;
    esac
    local mapping id location info
    local -a selected=("${allocated[@]}") args
    if [[ $1 == attention ]]; then selected=("${selected[0]}"); fi
    mapping=$(LC_ALL=C npu-smi info -m 2>/dev/null) || mapping=
    for id in "${selected[@]}"; do
        args=(-i "$id")
        if grep -Eiq 'chip[[:space:]]+logic[[:space:]]+id' <<< "$mapping"; then
            location=$(awk -v id="$id" '{gsub(/[|]/, " ")} $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && $3 == id {print $1, $2}' <<< "$mapping")
            [[ $location =~ ^([0-9]+)[[:space:]]([0-9]+)$ ]] || { echo "Cannot map logical device $id" >&2; return 1; }
            args=(-i "${BASH_REMATCH[1]}" -c "${BASH_REMATCH[2]}")
        fi
        if ! info=$(LC_ALL=C npu-smi info -t proc-mem "${args[@]}" 2>&1); then
            echo "Cannot read host process ownership for device $id: $info" >&2; return 1
        fi
        if grep -Eiq 'process[[:space:]]+id[[:space:]]*[:=][[:space:]]*[1-9][0-9]*' <<< "$info"; then
            printf 'Device %s is occupied:\n%s\n' "$id" "$info" >&2; return 1
        fi
        if ! grep -Eiq 'no running (process|task)|no process in device\.|no (process(es)?|tasks?) (is |are )?(found|running)|there (is|are) no process(es)?([.!]|$)|process (count|number)[[:space:]]*:[[:space:]]*0([^0-9]|$)|process id[[:space:]]*:[[:space:]]*(0|N/A|none)([[:space:]]|$)' <<< "$info"; then
            printf 'Unrecognized proc-mem output for device %s:\n%s\n' "$id" "$info" >&2; return 1
        fi
    done
}
if [[ $stage == qualify ]]; then
    "${inside[@]}" "$recipe/run_ascend950.sh" preflight
    for part in attention hccl roundtrip model model; do
        check_idle "$part"
        "${inside[@]}" "$recipe/run_ascend950.sh" "$part"
    done
    exit 0
fi
check_idle "$stage"
exec "${inside[@]}" "$recipe/run_ascend950.sh" "$stage"
