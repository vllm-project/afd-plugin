#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Eight-card variant: Attention DP2/TP2 with FlashComm1, FFN EP4.
set -euo pipefail
export ATTN_TP=2 FLASHCOMM1=1
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/4a4f_eager_dbo_dp4tp1.sh" "$@"
