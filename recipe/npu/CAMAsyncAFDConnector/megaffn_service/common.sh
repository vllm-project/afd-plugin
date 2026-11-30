#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
set -eo pipefail
umask 077
RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AFD_ROOT=$(cd "$RECIPE_DIR/../../../.." && pwd)
# These are recipe inputs, not new vLLM production flags.
: "${MEGAKERNEL_ROOT:?Set the MegaKernel MR checkout}"
: "${MK_TEST_OUTPUT:?Set the CANN 9.3 --test-output-dir}"
: "${MODEL:?Set the prepared real three-layer checkpoint directory}"
: "${AFD_SERVICE_MOCK_DIR:?Set a new private short path, e.g. /tmp/mk-accuracy}"
# Optional existing private environment; otherwise activate your Python/CANN first.
if [ -n "${AFD_ENV_SH:-}" ]; then source "$AFD_ENV_SH"; fi
source "$MK_TEST_OUTPUT/activate.sh"
export ENABLE_PLATFORM_A5=ON
export AFD_SERVICE_MOCK_DIR
# Test helpers default to 48; this recipe uses every real expert in each layer.
export MEGAFFN_TEST_LOCAL_EXPERTS=256
export TOKENIZER="${TOKENIZER:-$MODEL}"
mkdir -p "$AFD_SERVICE_MOCK_DIR/afd_service_mock-0.0.dist-info"
printf 'Metadata-Version: 2.1\nName: afd-service-mock\nVersion: 0.0\n' > "$AFD_SERVICE_MOCK_DIR/afd_service_mock-0.0.dist-info/METADATA"
printf '[vllm.general_plugins]\nafd_service_mock = vllm_service_mock:register\n' > "$AFD_SERVICE_MOCK_DIR/afd_service_mock-0.0.dist-info/entry_points.txt"
# Explicit opt-in test plugin. Never enable afd_service_mock in production.
export PYTHONPATH="$AFD_SERVICE_MOCK_DIR:$AFD_ROOT/tests/e2e/operators:$AFD_ROOT:$MEGAKERNEL_ROOT/python:$MK_TEST_OUTPUT/lib:$MEGAKERNEL_ROOT/examples/models/mega_ffn:${PYTHONPATH:-}"
export VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,ascend_service_profiling,afd,afd_service_mock
export GLOO_SOCKET_IFNAME=lo
export TMPDIR="${TMPDIR:-/tmp/afd-mk}"
export VLLM_CACHE_ROOT="$AFD_SERVICE_MOCK_DIR/cache/vllm"
export ASCEND_PROCESS_LOG_PATH="$AFD_SERVICE_MOCK_DIR/ascend-logs"
export ASCEND_WORK_PATH="$AFD_SERVICE_MOCK_DIR/ascend-work"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$ASCEND_PROCESS_LOG_PATH" "$ASCEND_WORK_PATH"
# Optional DSpark: both A and F must use the same switch/model. DBO stays off.
SPEC_ARGS=()
if [ "${DSPARK:-0}" = 1 ]; then
    SPEC_ARGS=(--speculative-config "$(python3 -c 'import json,os; print(json.dumps(dict(method="dspark", model=os.environ["MODEL"], num_speculative_tokens=5, enforce_eager=True)))')")
fi
cd "$AFD_SERVICE_MOCK_DIR"
