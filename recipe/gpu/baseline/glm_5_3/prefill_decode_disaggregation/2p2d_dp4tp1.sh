#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# GLM-5.3 (block-128 FP8) native vLLM prefill/decode disaggregation, no AFD,
# 2P2D: 1p1d_dp4tp1.sh with two prefill and two decode instances, each one
# DP4 x TP1 engine on one pod of 4 GPUs (four pods plus the proxy).
# ENABLE_MTP=1 drafts 3 tokens per decode step, 1 on the prefill.
# Settings and running in pods: recipe/gpu/common/README.md
# shellcheck disable=SC1091,SC2034  # the sourced recipe reads these variables

PREFILL_INSTANCES=${PREFILL_INSTANCES:-2}
DECODE_INSTANCES=${DECODE_INSTANCES:-2}

source "$(dirname "${BASH_SOURCE[0]}")/1p1d_dp4tp1.sh"
