#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
set -e
umask 077
RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AFD_ROOT=$(cd "$RECIPE_DIR/../../../.." && pwd)
: "${VENV:?Set VENV to the Python environment directory}"
: "${CANN_ROOT:?Set CANN_ROOT to the SDK directory}"
: "${MEGAKERNEL_ROOT:?Set MEGAKERNEL_ROOT to the source checkout}"
: "${MK_TEST_OUTPUT:?Set MK_TEST_OUTPUT to the --test-output-dir build output}"
: "${CUSTOM_OPP:?Set CUSTOM_OPP to the matching custom_transformer vendor directory}"
: "${TOKENIZER:?Set TOKENIZER to a local tokenizer directory}"
: "${AFD_SERVICE_MOCK_DIR:?Set a private shared run directory for A and F}"
source "$VENV/bin/activate"
source "$CANN_ROOT/set_env.sh"
source "$MK_TEST_OUTPUT/activate.sh"
export ASCEND_CUSTOM_OPP_PATH="$CUSTOM_OPP"
export ENABLE_PLATFORM_A5=ON
export AFD_SERVICE_MOCK_DIR
mkdir -p "$AFD_SERVICE_MOCK_DIR/afd_service_mock-0.0.dist-info"
printf 'Metadata-Version: 2.1\nName: afd-service-mock\nVersion: 0.0\n' > "$AFD_SERVICE_MOCK_DIR/afd_service_mock-0.0.dist-info/METADATA"
printf '[vllm.general_plugins]\nafd_service_mock = vllm_service_mock:register\n' > "$AFD_SERVICE_MOCK_DIR/afd_service_mock-0.0.dist-info/entry_points.txt"
export PYTHONPATH="$AFD_SERVICE_MOCK_DIR:$AFD_ROOT/tests/e2e/operators:$AFD_ROOT:$MEGAKERNEL_ROOT/python:$MK_TEST_OUTPUT/lib:$MEGAKERNEL_ROOT/examples/models/mega_ffn:${PYTHONPATH:-}"
export VLLM_PLUGINS=ascend,afd,afd_service_mock
export GLOO_SOCKET_IFNAME=lo
export TMPDIR="${TMPDIR:-/tmp/afd-mk}"
export TRITON_CACHE_DIR="$AFD_SERVICE_MOCK_DIR/cache/triton"
export VLLM_CACHE_ROOT="$AFD_SERVICE_MOCK_DIR/cache/vllm"
export XDG_CACHE_HOME="$AFD_SERVICE_MOCK_DIR/cache/xdg"
export ASCEND_PROCESS_LOG_PATH="$AFD_SERVICE_MOCK_DIR/ascend-logs"
export ASCEND_WORK_PATH="$AFD_SERVICE_MOCK_DIR/ascend-work"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME" "$ASCEND_PROCESS_LOG_PATH" "$ASCEND_WORK_PATH"
cd "$AFD_SERVICE_MOCK_DIR"
