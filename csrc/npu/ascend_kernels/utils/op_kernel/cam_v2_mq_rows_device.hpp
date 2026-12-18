// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <simt_api/asc_simt.h>
#include <c_api/asc_simd.h>
#include <deep_ep/common/simt.hpp>
#include "cam_v2_mq_poll_abi.h"
#include "afd_native_capacity.h"

namespace cam_v2 {
using namespace __cce_simt;

// Each warp independently compacts 32 consecutive local experts in expert order.
// The last lane reports the prefix for the next group. Only callers with a
// complete, stable generation publish these rows to the Scheduler.
__simt_callee__ __forceinline__ void store_row(__gm__ uint64_t* row, uint64_t generation,
    uint32_t expert, uint64_t layer, uint32_t tokens, uint32_t source, uint32_t lane, bool pa)
{
    static_assert(kInputWords == 14);
    asc_stcg(row + 0, generation);
    asc_stcg(row + 1, static_cast<uint64_t>(expert));
    asc_stcg(row + 2, layer);
    asc_stcg(row + 3, static_cast<uint64_t>(tokens));
    asc_stcg(row + 4, uint64_t{0});
    asc_stcg(row + 5, static_cast<uint64_t>(source));
    #pragma unroll
    for (int i = 6; i < 11; ++i) asc_stcg(row + i, uint64_t{0});
    asc_stcg(row + 11, static_cast<uint64_t>(lane + 1));
    asc_stcg(row + 12, static_cast<uint64_t>(pa ? 1 : 2));
    asc_stcg(row + 13, uint64_t{0});
}

template <uint32_t Sources, uint32_t Experts>
__simt_vf__ __aicore__ __launch_bounds__(32) void compact_experts(
    __gm__ uint32_t* counts, __gm__ uint64_t* rows, __gm__ uint32_t* result,
    uint64_t generation, uint64_t layer, uint32_t tokens, uint32_t lane)
{
    static_assert(Experts > 0 && Experts <= AfdNativeCapacity::kMaxRoutedExperts);
    const int tid = static_cast<int>(threadIdx.x);
    int offset = 0;
    int total = 0;
    int invalid = 0;
    #pragma unroll
    for (int base = 0; base < static_cast<int>(Experts); base += 32) {
        const int expert = base + tid;
        const auto n = expert < static_cast<int>(Experts) ? asc_ldcg(counts + expert) : 0U;
        const bool bad = n > tokens;
        invalid += bad;
        total += bad ? 0 : static_cast<int>(n);
        const int prefix = deep_ep::simt::warp_inclusive_sum(n != 0, tid);
        if (n) {
            store_row(rows + (offset + prefix - 1) * kInputWords,
                      generation, expert, layer, n, lane % Sources, lane, lane < Sources);
        }
        offset += deep_ep::simt::exchange(prefix, 31);
    }
    const auto sum = deep_ep::simt::warp_inclusive_sum(total, tid);
    const auto errors = deep_ep::simt::warp_inclusive_sum(invalid, tid);
    if (tid == 31) {
        const bool reject = errors || static_cast<uint32_t>(sum) >
            tokens * AfdNativeCapacity::kTopK;
        asc_stcg(result, reject ? kMaxRows + 1 : static_cast<uint32_t>(offset));
    }
    asc_threadfence();
}
} // namespace cam_v2
