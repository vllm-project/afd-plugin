#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Gemma 4 26B-A4B (BF16, text model) on DeepEPM2NAFDConnector, 2A2F
# FULL_DECODE_ONLY CUDA graphs: FFN DP2 x TP1 on the standalone FFN service and
# Attention DP2 x TP1. Set MTP_MODEL_PATH to add MTP speculative decoding.
# Settings and running in a pod: recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launcher reads these variables

AFD_CONNECTOR=${AFD_CONNECTOR:-DeepEPM2NAFDConnector}
LAYOUT=${LAYOUT:-2A2F}
MODEL_PATH=${MODEL_PATH:-/path/model_weights/gemma-4-26B-A4B-it}
# The MTP assistant (gemma-4-26B-A4B-it-assistant); unset runs without MTP.
MTP_MODEL_PATH=${MTP_MODEL_PATH:-}
NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-3}
ATTN_TP=${ATTN_TP:-1} FFN_TP=${FFN_TP:-1}
# The graphs hold 8, 16, 32 and 64 requests. With MTP a decode step verifies
# 1 + NUM_SPECULATIVE_TOKENS tokens per request.
TOKENS_PER_REQUEST=1
if [[ -n "$MTP_MODEL_PATH" ]]; then
  TOKENS_PER_REQUEST=$((NUM_SPECULATIVE_TOKENS + 1))
fi
MODE=graph   # ascending
CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-$((8 * TOKENS_PER_REQUEST)),$((16 * TOKENS_PER_REQUEST)),$((32 * TOKENS_PER_REQUEST)),$((64 * TOKENS_PER_REQUEST))}
# Both roles serve the text model.
SERVE_ARGS=(--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}'
            --max-num-seqs 64 --max-num-batched-tokens 4096 --max-model-len 4096)
# The MTP assistant has no experts, so only Attention loads and runs it. With
# the assistant, vLLM's default H100 attention backend allows only piecewise
# CUDA graphs, and AFD's Attention needs full decode graphs, so MTP runs on
# Triton attention. Arguments in ATTN_ARGS override these. The launcher splits
# ATTN_ARGS on whitespace, so a space in the path becomes JSON's \u0020.
if [[ -n "$MTP_MODEL_PATH" ]]; then
  MTP_MODEL_JSON=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1]).replace(" ", "\\u0020"))' "$MTP_MODEL_PATH") || exit 1
  ATTN_ARGS="--speculative-config {\"method\":\"mtp\",\"model\":${MTP_MODEL_JSON},\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}} --attention-backend TRITON_ATTN ${ATTN_ARGS:-}"
fi

source "${AFD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/afd_colocation.sh}"
afd_colocation_serve "$@"
