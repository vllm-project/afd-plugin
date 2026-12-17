#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# GLM-5.3 (block-128 FP8) prefill/decode disaggregation with MTP, two native
# prefill instances and one AFD decode on DeepEPM2NAFDConnector:
# multipod_pd_afd_mtp_fp8.sh with PREFILL_INSTANCES (2) prefill instances,
# each the prefill of
# baseline/glm_5_3/prefill_decode_disaggregation/multipod_pd_mtp_fp8.sh, and
# one 8-GPU AFD decode. HW picks the profile: gb200 = 2 x prefill DP8 over
# 2 x 4 GPUs, decode 0A4F,4A0F (24 GPUs); h100 = 2 x prefill DP32 over
# 4 x 8 GPUs, decode 0A8F,8A0F. Each prefill instance runs its pods with its own
# LEADER_HOST; the proxy takes every instance leader in PREFILL_HOSTS.
# Settings and running in pods: recipe/gpu/common/README.md
# shellcheck disable=SC1091,SC2034  # the sourced recipe reads these variables

PD_PREFILL_INSTANCES=${PREFILL_INSTANCES:-2}   # the proxy requires that many
case ${HW:-gb200} in
    gb200) LAYOUT=${LAYOUT:-0A4F,4A0F} ;;
    h100) LAYOUT=${LAYOUT:-0A8F,8A0F} ;;
esac

source "$(dirname "${BASH_SOURCE[0]}")/multipod_pd_afd_mtp_fp8.sh"
