#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Gemma 4 26B-A4B (BF16, text model) on DeepEPM2NAFDConnector, 2A2F
# FULL_DECODE_ONLY CUDA graphs and DBO: FFN DP2 x TP1 on the standalone FFN
# service and Attention DP2 x TP1.
# Settings and running in a pod: recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launcher reads these variables

AFD_CONNECTOR=${AFD_CONNECTOR:-DeepEPM2NAFDConnector}
LAYOUT=${LAYOUT:-2A2F}
MODEL_PATH=${MODEL_PATH:-/path/model_weights/gemma-4-26B-A4B-it}
ATTN_TP=${ATTN_TP:-1} FFN_TP=${FFN_TP:-1}
MODE=graph CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-8,16,32,64}   # ascending
# Both roles serve the text model. vLLM 0.34's default FA4 attention corrupts
# Gemma 4's output on H100; Triton attention does not.
SERVE_ARGS=(--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}' --attention-backend TRITON_ATTN
            --max-num-seqs 64 --max-num-batched-tokens 4096 --max-model-len 4096
            --enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 8)

source "${AFD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/afd_colocation.sh}"
afd_colocation_serve "$@"
