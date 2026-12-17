#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# DeepSeek-V2-Lite (BF16) on DeepEPM2NAFDConnector over the NCCL transport
# (transport: nccl; no DeepEP or afdEP-comm, SM80 or newer such as 4x L4),
# 2A2F FULL_DECODE_ONLY CUDA graphs: FFN DP2 x TP1 on the standalone FFN
# service (FFN_LAUNCH=faas) and Attention DP2 x TP1.
# expandable_segments:True on the FFN is rejected at startup (the pages of a
# receive buffer move under the transfer that holds its address).
# Settings and running in a pod: recipe/gpu/common/README.md
# shellcheck disable=SC1090,SC2034  # the sourced launcher reads these variables

AFD_CONNECTOR=${AFD_CONNECTOR:-DeepEPM2NAFDConnector}
LAYOUT=${LAYOUT:-2A2F}
MODEL_PATH=${MODEL_PATH:-/path/model_weights/DeepSeek-V2-Lite}
ATTN_TP=${ATTN_TP:-1} FFN_TP=${FFN_TP:-1}
FFN_LAUNCH=${FFN_LAUNCH:-faas}   # as its E2E case; worker runs vllm serve
MODE=graph CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-8,16,32,64}   # ascending
CONNECTOR_CONFIG=${CONNECTOR_CONFIG:-'"transport": "nccl"'}
SERVE_ARGS=(--enable-ep-weight-filter --max-num-seqs 64 --max-num-batched-tokens 4096 --max-model-len 4096)

source "${AFD_RECIPE_LIB:-$(dirname "${BASH_SOURCE[0]}")/../../../common/afd_colocation.sh}"
afd_colocation_serve "$@"
