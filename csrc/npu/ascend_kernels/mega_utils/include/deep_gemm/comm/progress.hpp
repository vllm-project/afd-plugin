/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Wait for block progress and diagnose stalled device work.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <c_api/asc_simd.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>
#include <utils/debug/asc_assert.h>

namespace deep_gemm::mega_moe::comm {

// The predicate may advance work; true means the wait is complete
template <typename pred_t, typename print_timeout_t>
__aicore__ __forceinline__ void wait_until(const pred_t& pred, const print_timeout_t& print_timeout) {
    // 60 seconds at 1 GHz on Ascend 950DT
    constexpr uint64_t kNumTimeoutCycles = 60ull * 1'000'000'000;
    const auto start_cycle = static_cast<uint64_t>(asc_get_system_cycle());
    while (not pred()) {
        if (static_cast<uint64_t>(asc_get_system_cycle()) - start_cycle >= kNumTimeoutCycles) {
            print_timeout();
            trap();
        }
    }
}

__aicore__ inline void print_local_timeout(uint32_t rank_idx) {
    __asc_aicore::printf("MegaMoE local wait timeout: rank=%u core=%u\n", rank_idx, block_idx);
}

template <const auto& kWorkspace>
__aicore__ inline bool is_block_ready(__gm__ uint8_t* buffer, layout::ProgressStage stage,
                                      uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    constexpr auto& kConfig = kWorkspace.config;
    // Each shard increases monotonically; their sum cannot publish readiness early
    uint32_t completed = 0;
    #pragma unroll
    for (uint32_t shard_idx = 0; shard_idx < layout::kNumProgressShards; ++ shard_idx)
        completed += asc_load_dev(kWorkspace.progress.blocks.template get_ptr<uint8_t>(buffer,
            kConfig.get_progress_idx(stage, progress_slot_idx, shard_idx, kWorkspace.num_max_progress_blocks)));
    return completed >= num_expected_completions;
}

__aicore__ __forceinline__ void backoff(uint64_t cycles = 64u) {
    const auto until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

template <const auto& kWorkspace>
__aicore__ inline void wait_for_block(__gm__ uint8_t* buffer, uint32_t rank_idx, layout::ProgressStage stage,
                                      uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    wait_until([&]() __aicore__ {
        if (is_block_ready<kWorkspace>(buffer, stage, progress_slot_idx, num_expected_completions))
            return true;
        backoff();
        return false;
    }, [&]() __aicore__ { print_local_timeout(rank_idx); });
}

} // namespace deep_gemm::mega_moe::comm
