#pragma once

#include <deep_gemm/comm/progress.hpp>
#include <deep_gemm/layout/async_mega.hpp>

namespace deep_gemm::mega_moe::async_mega_ffn {
using namespace split;

// Each F has one claimant. Probe complete DP/slot groups without consuming
// any partial group or forcing a ready DBO slot to wait for its sibling.
template <uint32_t CP>
__aicore__ inline void claim(__gm__ Control* ctl, GM base, uint64_t step,
                             __gm__ uint32_t* receipt, uint32_t owner, uint32_t layers) {
    constexpr uint32_t queues = kLanes / CP;
    static_assert(kF<CP>.config.get_num_max_m_blocks() >= kLocal + CP * kRoutes / layout::BLOCK_M);
    uint32_t lane = asc_load_dev(&ctl->next);
    uint64_t tag = 0;
    uint64_t members[CP]{};
    // One second at 1 GHz on 950DT. Leave the longer watchdog in place
    // for stalled cores and for the compute and return paths.
    constexpr uint64_t kIdleCycles = 1'000'000'000ull;
    constexpr uint32_t kIdleLane = 0xffffffffu;  // int32 -1 in a zero-generation receipt
    const auto start = kReturnOnIdle ? static_cast<uint64_t>(asc_get_system_cycle()) : 0ull;
    bool idle = false;
    comm::wait_until([&]() __aicore__ {
        for (uint32_t attempt = 0; attempt < queues; ++attempt) {
            uint32_t total = 0, ready = 0;
            for (uint32_t m = 0; m < CP; ++m) {
                const uint32_t src = physical_lane<CP>(lane, m);
                const uint64_t posted = asc_load_dev(&ctl->posted[src].value);
                const uint64_t previous = asc_load_dev(&ctl->consumed[src].value);
                if (posted == previous)
                    break;
                if (generation(posted) != generation(previous) + 1 || layer(posted) >= layers ||
                    rows(posted) > kCapacity || (m && (posted >> kRowBits) != (members[0] >> kRowBits))) {
                    __asc_aicore::printf("FFN mismatched CP ticket F=%u lane=%u src=%u tag=%llu prior=%llu first=%llu\n",
                                         owner, lane, src, posted, previous, members[0]);
                    trap();
                }
                members[m] = posted;
                total += rows(posted);
                ++ready;
            }
            if (ready == CP) {
                tag = ticket(generation(members[0]), layer(members[0]), total);
                return true;
            }
            lane = (lane + 1) % queues;
        }
        // An A may only close after both receives have drained on the device.
        for (uint32_t a = 0; a < kAttention; ++a) {
            if (asc_load_dev(&ctl->closed[a].value) == 0) {
                if constexpr (kReturnOnIdle) {
                    if (static_cast<uint64_t>(asc_get_system_cycle()) - start >= kIdleCycles) {
                        // Publish a zero tag and the normal claim_step below so
                        // every AIC/AIV retires without advancing any queue.
                        idle = true;
                        return true;
                    }
                }
                comm::backoff();
                return false;
            }
        }
        return true;
    }, [&]() __aicore__ { __asc_aicore::printf("FFN idle timeout F=%u step=%llu\n", owner, step); });

    asc_sync_data_barrier(DSB_DDR);
    uint32_t routes = 0, blocks = 0;
    if (tag) {
        const auto scratch = base + kStart;
        __gm__ Inbox* inputs[CP];
        uint32_t remaining[CP];
        #pragma unroll
        for (uint32_t m = 0; m < CP; ++m) {
            inputs[m] = inbox<CP>(base, physical_lane<CP>(lane, m));
            remaining[m] = rows(members[m]) * kTopK;
        }
        // Concatenate only the live rows of one expert. Compute the M-block
        // count once per merged expert, not once per CP source.
        for (uint32_t e = 0; e < kLocal; ++e) {
            const auto ends = kF<CP>.expert_src_m_end.get_ptr(scratch, e * kF<CP>.config.src_m_end_gm_stride);
            uint32_t prefix = 0;
            #pragma unroll
            for (uint32_t m = 0; m < CP; ++m) {
                const uint32_t count = asc_load_dev(&inputs[m]->count[e]);
                if (count > remaining[m]) {
                    __asc_aicore::printf("FFN overflow F=%u lane=%u member=%u tag=%llu expert=%u\n",
                                         owner, lane, m, members[m], e);
                    trap();
                }
                remaining[m] -= count;
                prefix += count;
                asc_store_dev(ends + m, prefix);
            }
            routes += prefix;
            blocks += kF<CP>.config.template get_routed_m_blocks<false>(prefix);
        }
        asc_store_dev(kF<CP>.routed_m_block_count.get_ptr(scratch), blocks);
        #pragma unroll
        for (uint32_t m = 0; m < CP; ++m)
            asc_store_dev(&ctl->consumed[physical_lane<CP>(lane, m)].value, members[m]);
        asc_store_dev(&ctl->next, (lane + 1) % queues);
    }
    asc_store_dev(&ctl->lane, lane);
    asc_store_dev(&ctl->selected, tag);
    if (receipt != nullptr) {
        asc_store_dev(receipt, generation(tag));
        asc_store_dev(receipt + 1, idle ? kIdleLane : lane);
        asc_store_dev(receipt + 2, layer(tag));
        asc_store_dev(receipt + 3, rows(tag));
        asc_store_dev(receipt + 4, routes);
    }
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(&ctl->claim_step.value, step);
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline layout::LinearWeights load_pair(__gm__ uint64_t* p) {
    return {__builtin_bit_cast(__gm__ const uint8_t*, asc_load_dev(p)),
            __builtin_bit_cast(__gm__ const int16_t*, asc_load_dev(p + 1))};
}
} // namespace deep_gemm::mega_moe::async_mega_ffn
