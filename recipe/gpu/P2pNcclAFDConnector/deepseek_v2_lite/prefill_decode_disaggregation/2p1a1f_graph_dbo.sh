#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# DeepSeek-V2-Lite on P2pNcclAFDConnector, 2P1A1F prefill/decode
# disaggregation, graph + DBO. See recipe/gpu/common/README.md.
# shellcheck disable=SC1091,SC2034  # the sourced launcher reads these variables

AFD_CONNECTOR=${AFD_CONNECTOR:-P2pNcclAFDConnector} NUM_PREFILL=${NUM_PREFILL:-2}
MODEL_PATH=${MODEL_PATH:-/home/models/hub/models--deepseek-ai--DeepSeek-V2-Lite/snapshots/604d5664dddd88a0433dbae533b7fe9472482de0}
MODE=graph CUDAGRAPH_CAPTURE_SIZES=${CUDAGRAPH_CAPTURE_SIZES:-64}
SERVE_ARGS=(--max-num-seqs 64 --max-num-batched-tokens 64
            --enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 12)
PREFILL_ARGS=(--max-num-seqs 64 --max-num-batched-tokens 64 --max-model-len 8192)

source "$(dirname "${BASH_SOURCE[0]}")/../../../common/afd_disaggregation.sh"
afd_disaggregation_serve "$@"
