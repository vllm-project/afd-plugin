#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# GLM-5.3 (block-128 FP8) native vLLM prefill/decode disaggregation, no AFD,
# one role per pod: ROLE=prefill|decode|proxy. Each instance is one DP x TP1
# expert-parallel engine over PODS_PER_INSTANCE pods (POD_INDEX 0 leads). HW
# picks the profile: gb200 = 2 pods x 4 GPUs (DP8), h100 = 4 pods x 8 GPUs
# (DP32). The control of
# DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/multipod_pd_afd_fp8.sh,
# whose prefill is this recipe's prefill.
# Settings and running in pods: recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launcher reads these variables

MODEL_PATH=${MODEL_PATH:-/path/model_weights/GLM-5.3}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm-5.3}
PD_ROLES="prefill decode proxy" DECODE_PORT=18303
case ${HW:-gb200} in
    gb200) GPUS_PER_POD=${GPUS_PER_POD:-4} PODS_PER_INSTANCE=${PODS_PER_INSTANCE:-2} ;;
    h100) GPUS_PER_POD=${GPUS_PER_POD:-8} PODS_PER_INSTANCE=${PODS_PER_INSTANCE:-4} ;;
    *) echo "HW must be gb200 or h100, got '$HW'" >&2; exit 1 ;;
esac
MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}

# Prefill: identical in multipod_pd_afd_fp8.sh, so both deployments share it.
ENGINE_ARGS=(--enable-ep-weight-filter --kv-cache-dtype fp8 --max-model-len "$MAX_MODEL_LEN"
             --moe-backend "${MOE_BACKEND:-deep_gemm}" --enable-prefix-caching)
PREFILL_ARGS=(--enforce-eager --max-num-seqs "${MAX_NUM_SEQS_PREFILL:-8}"
              --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-16384}"
              --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION_PREFILL:-0.90}")

# Decode: FULL_DECODE_ONLY graphs up to the largest capture size; larger
# batches run without a graph.
CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-1,2,4,8}   # ascending
DECODE_ARGS=(--max-num-seqs "${MAX_NUM_SEQS_DECODE:-16}"
             --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION_DECODE:-0.9}"
             --max-cudagraph-capture-size "${CUDAGRAPH_CAPTURE_SIZES##*,}"
             --compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": [${CUDAGRAPH_CAPTURE_SIZES}]}")
# MTP: NUM_SPECULATIVE_TOKENS > 0 drafts that many tokens per decode step with
# GLM's MTP layer. NIXL requires the prefill to run the same draft model (it
# fills the MTP layer's KV), at its own depth NUM_SPECULATIVE_TOKENS_PREFILL.
# Identical in multipod_pd_afd_fp8.sh, where Attention takes the decode's.
if (( ${NUM_SPECULATIVE_TOKENS:-0} > 0 )); then
    PREFILL_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS_PREFILL:-1}}")
    DECODE_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}")
fi
# A cold load of the 756 GB checkpoint outlasts vLLM's 600 s front-end wait.
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}

source "${PD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/pd_multipod.sh}"
pd_multipod_serve "$@"
