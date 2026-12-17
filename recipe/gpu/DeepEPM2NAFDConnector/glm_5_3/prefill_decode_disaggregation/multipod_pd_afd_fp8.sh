#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# GLM-5.3 (block-128 FP8) prefill/decode disaggregation with a native vLLM
# prefill and an AFD decode on DeepEPM2NAFDConnector, one role per pod:
# ROLE=prefill|afd|proxy. The prefill is the one of
# baseline/glm_5_3/prefill_decode_disaggregation/multipod_pd_fp8.sh. The decode
# is one Attention + FFN deployment over the pods of LAYOUT (pod POD_INDEX runs
# entry AFD_<POD_INDEX>); Attention takes the KV over NIXL, the FFN (the
# standalone FFN service, DeepGEMM FP8 experts) holds none. HW picks the
# profile: gb200 = prefill DP8 over 2 x 4 GPUs, decode 0A4F,0A4F,4A0F,4A0F;
# h100 = prefill DP32 over 4 x 8 GPUs, decode 0A8F,0A8F,8A0F,8A0F.
# Settings and running in pods: recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launchers read these variables

MODEL_PATH=${MODEL_PATH:-/path/model_weights/GLM-5.3}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm-5.3}
PD_ROLES="prefill afd proxy" DECODE_PORT=18000   # the Attention API
case ${HW:-gb200} in
    gb200) GPUS_PER_POD=${GPUS_PER_POD:-4} PODS_PER_INSTANCE=${PODS_PER_INSTANCE:-2}
           LAYOUT=${LAYOUT:-0A4F,0A4F,4A0F,4A0F} ;;
    h100) GPUS_PER_POD=${GPUS_PER_POD:-8} PODS_PER_INSTANCE=${PODS_PER_INSTANCE:-4}
          LAYOUT=${LAYOUT:-0A8F,0A8F,8A0F,8A0F} ;;
    *) echo "HW must be gb200 or h100, got '$HW'" >&2; exit 1 ;;
esac
MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}

# Prefill: identical in multipod_pd_fp8.sh, so both deployments share it.
ENGINE_ARGS=(--enable-ep-weight-filter --kv-cache-dtype fp8 --max-model-len "$MAX_MODEL_LEN"
             --moe-backend "${MOE_BACKEND:-deep_gemm}" --enable-prefix-caching)
PREFILL_ARGS=(--enforce-eager --max-num-seqs "${MAX_NUM_SEQS_PREFILL:-8}"
              --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-16384}"
              --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION_PREFILL:-0.90}")

# Decode (afd_colocation.sh): FFN only: its block-FP8 experts run vLLM's
# DeepGEMM grouped GEMMs, so the dispatch payload is FP8. A --moe-backend in
# FFN_ARGS overrides it.
AFD_CONNECTOR=${AFD_CONNECTOR:-DeepEPM2NAFDConnector}
FFN_ARGS="--moe-backend deep_gemm ${FFN_ARGS:-}"
MODE=${MODE:-graph}
CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-1,2,4,8,16,24,32}   # ascending
ATTN_BATCHED_TOKENS=4096
SERVE_ARGS=(--enable-ep-weight-filter --kv-cache-dtype fp8 --max-model-len "$MAX_MODEL_LEN"
            --max-num-seqs "${MAX_NUM_SEQS_ATTN:-32}" --max-num-batched-tokens "$ATTN_BATCHED_TOKENS"
            --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION_DECODE:-0.9}")
# DBO=1 splits decode steps into two micro-batches. The prefill threshold stays
# above the step's token budget, because micro-batched GLM prefill is not yet
# correct.
[[ ${DBO:-0} == 1 ]] && SERVE_ARGS+=(--enable-dbo --dbo-decode-token-threshold 2
                                     --dbo-prefill-token-threshold $((ATTN_BATCHED_TOKENS + 1)))
# MTP: NUM_SPECULATIVE_TOKENS > 0 drafts that many tokens per decode step with
# GLM's MTP layer, natively on the Attention ranks (its experts stay there); the
# FFN serves the target's experts only and takes no speculative config. NIXL
# requires the prefill to run the same draft model (it fills the MTP layer's
# KV), at its own depth NUM_SPECULATIVE_TOKENS_PREFILL. ATTN_ARGS is split on
# whitespace: the JSON has no spaces. With DBO, vLLM raises the decode
# threshold to one request per micro-batch.
if (( ${NUM_SPECULATIVE_TOKENS:-0} > 0 )); then
    PREFILL_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS_PREFILL:-1}}")
    ATTN_ARGS="--speculative-config={\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}} ${ATTN_ARGS:-}"
fi
# A cold load of the 756 GB checkpoint outlasts vLLM's 600 s front-end wait.
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}

source "${PD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/pd_multipod.sh}"
pd_multipod_serve "$@"
