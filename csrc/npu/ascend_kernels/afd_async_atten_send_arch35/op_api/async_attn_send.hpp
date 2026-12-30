/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Validate slot publication and shutdown requests for Attention Send.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include "async_common.hpp"
#include "../jit_kernels/async_attn_send.hpp"

namespace deep_gemm::mega_moe::async_attn_send {

static void send(split::Endpoint& ep, uint32_t slot, uint64_t tag) {
    if (tag != 0)
        ep.check_ticket(slot, tag);
    else
        DJ_HOST_ASSERT(ep.rank < split::kAttention && slot == 0);
    launch_async_attn_send(ep.shape, ep.width, ep.address(), slot, tag, ep.send_bucket);
}

} // namespace deep_gemm::mega_moe::async_attn_send
