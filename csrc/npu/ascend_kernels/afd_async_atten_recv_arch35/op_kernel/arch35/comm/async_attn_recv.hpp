/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Wait for all FFN owners to acknowledge the requested slot generation.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/comm/progress.hpp>
#include <deep_gemm/layout/async_mega.hpp>

namespace deep_gemm::mega_moe::async_attn_recv {
using namespace split;

__aicore__ inline void wait_for_owner_writes(layout::SymBuffer sym, uint32_t slot, uint64_t tag) {
    const auto ctl = control(local_base(sym));
    for (uint32_t f = 0; f < kOwners; ++f) {
        const auto ack = &ctl->done[slot][f].value;
        comm::wait_until([&]() __aicore__ {
            if (asc_load_dev(ack) == tag)
                return true;
            comm::backoff();
            return false;
        }, [&]() __aicore__ {
            __asc_aicore::printf("Recv timeout A=%u slot=%u F=%u tag=%llu observed=%llu\n",
                                 sym.rank_idx, slot, f, tag, asc_load_dev(ack));
        });
    }
    asc_sync_data_barrier(DSB_DDR);
}
} // namespace deep_gemm::mega_moe::async_attn_recv
