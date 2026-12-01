#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo 'AFD_IMAGE=<A5 image> AFD_WORK=<host dir> AFD_E2E_DEVICES=<allocated IDs> bash container_ascend950.sh [--detach NAME] [docker run options]'
    echo 'Optional AFD_URMA_ROOT contains urma-core/ and urma-providers/. AFD_DOCKER_HOST selects the Docker daemon.'
    exit 0
fi
if [[ -n ${AFD_DOCKER_HOST:-} ]]; then export DOCKER_HOST="$AFD_DOCKER_HOST"; fi
export HCCL_IF_IP=${HCCL_IF_IP:-${AFD_HCCL_IF_IP:-}} HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-${AFD_HCCL_IFNAME:-}}
launch=(--rm -it)
command=(bash)
if [[ ${1:-} == --detach ]]; then
    [[ ${2:-} =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo 'Specify a Docker container name after --detach' >&2; exit 2; }
    launch=(-d --name "$2")
    command=(sleep infinity)
    shift 2
fi
: "${AFD_IMAGE:?use the qualified A5 aarch64 CANN development/serving image}"
: "${AFD_WORK:?select a persistent host directory}"
: "${AFD_E2E_DEVICES:?select the allocated physical device IDs}"
[[ $AFD_E2E_DEVICES =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Invalid device list" >&2; exit 2; }
repo=$(realpath -- "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)")
work=$(realpath -m -- "$AFD_WORK")
case "$work" in /|"$repo"|"$repo"/*) echo "Set AFD_WORK to a dedicated directory outside the checkout" >&2; exit 2;; esac
mkdir -p -- "$work"
args=("${launch[@]}" --init --network host --ipc host --workdir /workspace/afd-plugin
      -v "$repo:/workspace/afd-plugin:ro" -v "$work:/work/afd"
      -e AFD_WORK=/work/afd -e AFD_RESULTS=/work/afd/results
      -e "AFD_E2E_DEVICES=$AFD_E2E_DEVICES" -e "ASCEND_RT_VISIBLE_DEVICES=$AFD_E2E_DEVICES"
      -e HCCL_IF_IP -e HCCL_SOCKET_IFNAME
      -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace/afd-plugin)
IFS=, read -r -a cards <<< "$AFD_E2E_DEVICES"
for id in "${cards[@]}"; do
    dev="/dev/davinci$id"
    [[ -c $dev ]] || { echo "Missing allocated device $dev" >&2; exit 1; }
    args+=(--device "$dev")
done
for dev in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc /dev/ummu /dev/ummu/tid /dev/ubcore /dev/ubcore/ubcore /dev/uburma/* /dev/infiniband/*; do
    if [[ -c $dev ]]; then args+=(--device "$dev"); fi
done
for path in /usr/local/Ascend/driver /usr/local/Ascend/firmware /usr/local/dcmi /usr/local/bin/npu-smi /usr/local/sbin/npu-smi /etc/hccn.conf /etc/hixlep; do
    if [[ -e $path ]]; then args+=(-v "$path:$path:ro"); fi
done
mount_urma_library() {
    local dir=$1 name=$2 dest=$3 source="" file base major
    local -A aliases=(["$name"]=1)
    if [[ -f $dir/$name ]]; then source=$dir/$name
    elif [[ -f $dir/$name.0 ]]; then source=$dir/$name.0
    else
        for file in "$dir/$name".[0-9]*; do
            [[ -f $file ]] || continue
            if [[ -n $source && ! $source -ef $file ]]; then
                echo "Multiple versions of $name in $dir; select one with a $name symlink" >&2
                return 1
            fi
            source=$file
        done
    fi
    [[ -n $source ]] || { echo "Missing $dir/$name" >&2; return 1; }
    for file in "$dir/$name".[0-9]*; do
        [[ -f $file && $file -ef $source ]] || continue
        base=${file##*/}
        major=${base#"$name."}
        aliases["$base"]=1
        aliases["$name.${major%%.*}"]=1
    done
    source=$(realpath -- "$source")
    base=${source##*/}
    if [[ $base == "$name".[0-9]* ]]; then
        major=${base#"$name."}
        aliases["$base"]=1
        aliases["$name.${major%%.*}"]=1
    fi
    for base in "${!aliases[@]}"; do args+=(-v "$source:$dest/$base:ro"); done
}
if [[ -n ${AFD_URMA_ROOT:-} ]]; then
    args+=(-e AFD_CHECK_MOUNTED_URMA=1)
    for lib in liburma.so liburma_common.so; do
        mount_urma_library "$AFD_URMA_ROOT/urma-core" "$lib" /usr/lib64
    done
    for lib in liburma-udma.so liburma_ubagg.so; do
        mount_urma_library "$AFD_URMA_ROOT/urma-providers" "$lib" /usr/lib64/urma
    done
fi
model=${AFD_NPU_E2E_MODEL:-${AFD_MODEL:-}}
if [[ -n $model ]]; then
    [[ -f $model/config.json ]] || { echo "Missing checkpoint config.json under $model" >&2; exit 2; }
    args+=(-v "$(realpath -- "$model"):/models/DeepSeek-V4-Flash:ro" -e AFD_NPU_E2E_MODEL=/models/DeepSeek-V4-Flash)
fi
exec docker run "${args[@]}" "$@" "$AFD_IMAGE" "${command[@]}"
