#pragma once

#include <deep_gemm/comm/progress.hpp>
#include <deep_gemm/layout/async_mega.hpp>

namespace deep_gemm::mega_moe::async_mega_ffn {
using namespace split;

// One F stream, one claimant per invocation. A lane remains immutable until
// this owner acknowledges it. The cursor skips absent DPs and empty DBO slots.
__aicore__ inline void claim(__gm__ Control* ctl, GM base, uint64_t step,
                             __gm__ uint32_t* receipt, uint32_t owner, uint32_t layers) {
    uint32_t lane = asc_load_dev(&ctl->next);
    uint64_t tag = 0;
    comm::wait_until([&]() __aicore__ {
        for (uint32_t attempt = 0; attempt < kLanes; ++attempt) {
            const uint64_t posted = asc_load_dev(&ctl->posted[lane].value);
            const uint64_t previous = asc_load_dev(&ctl->consumed[lane].value);
            if (generation(posted) > generation(previous)) {
                if (generation(posted) != generation(previous) + 1 || layer(posted) >= layers ||
                    !rows(posted) || rows(posted) > kCapacity) {
                    __asc_aicore::printf("FFN bad ticket F=%u lane=%u tag=%llu prior=%llu\n", owner, lane, posted, previous);
                    trap();
                }
                tag = posted;
                return true;
            }
            lane = (lane + 1) % kLanes;
        }
        // An A may only close after both receives have drained on the device.
        for (uint32_t a = 0; a < kAttention; ++a) {
            if (asc_load_dev(&ctl->closed[a].value) == 0) {
                comm::backoff();
                return false;
            }
        }
        return true;
    }, [&]() __aicore__ { __asc_aicore::printf("FFN idle timeout F=%u step=%llu\n", owner, step); });

    asc_sync_data_barrier(DSB_DDR);
    uint32_t routes = 0, blocks = 0;
    if (tag) {
        const auto input = inbox(base, lane);
        const auto scratch = base + kStart;
        for (uint32_t e = 0; e < kLocal; ++e) {
            const uint32_t count = asc_load_dev(&input->count[e]);
            if (count > rows(tag) * kTopK - routes) {
                __asc_aicore::printf("FFN overflow F=%u lane=%u tag=%llu expert=%u\n", owner, lane, tag, e);
                trap();
            }
            routes += count;
            blocks += kF.config.get_routed_m_blocks<false>(count);
            // Exactly one live source per claim, no padding between live rows.
            asc_store_dev(kF.expert_src_m_end.get_ptr(scratch, e * kF.config.src_m_end_gm_stride), count);
        }
        asc_store_dev(kF.routed_m_block_count.get_ptr(scratch), blocks);
        asc_store_dev(&ctl->consumed[lane].value, tag);
        asc_store_dev(&ctl->next, (lane + 1) % kLanes);
    }
    asc_store_dev(&ctl->lane, lane);
    asc_store_dev(&ctl->selected, tag);
    if (receipt != nullptr) {
        asc_store_dev(receipt, generation(tag));
        asc_store_dev(receipt + 1, lane);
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
