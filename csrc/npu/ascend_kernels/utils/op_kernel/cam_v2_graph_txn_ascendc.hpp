// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

// AscendC device-side helpers for the Phase 3 CAM V2 Graph Replay transaction
// state. Wraps the host/device-shared layout in cam_v2_graph_txn.hpp with the
// CANN 9.3.0 arch35 scalar GM atomic CAS and bypass-DCache load/store APIs.

#include "cam_v2_graph_txn.hpp"

#if defined(__CCE_IS_AICORE__)

#include <c_api/atomic/scalar_atomic.h>
#include <c_api/scalar_compute/scalar_load.h>
#include <simt_api/device_sync_functions.h>

namespace afd::cam_v2::graph {

__aicore__ inline bool cam_v2_valid_pa_base_dev(uint64_t base, uint64_t reserved_rounds) {
    return base != 0 && reserved_rounds != 0 && base <= kCamV2MaxGeneration - (reserved_rounds - 1);
}


// Atomically advance the issue-domain cursor by `count` and return the base
// generation, or 0 on overflow / unarmed domain. `domain` is a GM view of a
// 128-byte CamV2IssueDomain.
__aicore__ inline uint64_t cam_v2_claim_range_dev(__gm__ CamV2IssueDomain* domain, uint64_t count) {
    if (domain == nullptr || count == 0) {
        return 0;
    }
    auto* next_gen_ptr = reinterpret_cast<__gm__ uint64_t*>(&domain->next_generation);
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t observed = asc_load_dev(next_gen_ptr);
        if (observed == 0 || observed > kCamV2MaxGeneration - (count - 1)) {
            return 0;
        }
        const uint64_t desired = observed + count;
        const uint64_t prior = asc_atomic_cas(next_gen_ptr, observed, desired);
        if (prior == observed) {
            return observed;
        }
    }
    return 0;
}

__aicore__ inline void cam_v2_store_u64_dev(__gm__ uint64_t* ptr, uint64_t val) {
    asc_store_dev(ptr, val);
}

__aicore__ inline void cam_v2_store_u32_dev(__gm__ uint32_t* ptr, uint32_t val) {
    asc_store_dev(ptr, val);
}

// Publish a fully-formed txn cell to GM with a release fence so CR observes a
// consistent snapshot. All data fields are written first, then a release fence,
// then the phase word last (phase acts as the ready flag).
__aicore__ inline void cam_v2_publish_txn_cell(__gm__ CamV2TxnCell* cell, const CamV2TxnCell& src) {
    if (cell == nullptr) {
        return;
    }
    auto* base_ptr = reinterpret_cast<__gm__ uint64_t*>(&cell->base_generation);
    auto* phase_ptr = reinterpret_cast<__gm__ uint32_t*>(&cell->phase);
    auto* mode_ptr = reinterpret_cast<__gm__ uint32_t*>(&cell->mode);
    auto* reserved_ptr = reinterpret_cast<__gm__ uint32_t*>(&cell->reserved_rounds);
    auto* issued_ptr = reinterpret_cast<__gm__ uint32_t*>(&cell->issued_round);
    auto* valid_ptr = reinterpret_cast<__gm__ uint32_t*>(&cell->valid_tokens);
    auto* error_ptr = reinterpret_cast<__gm__ uint32_t*>(&cell->error);

    asc_store_dev(base_ptr, src.base_generation);
    asc_store_dev(mode_ptr, src.mode);
    asc_store_dev(reserved_ptr, src.reserved_rounds);
    asc_store_dev(issued_ptr, src.issued_round);
    asc_store_dev(valid_ptr, src.valid_tokens);
    asc_store_dev(error_ptr, src.error);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    asc_store_dev(phase_ptr, src.phase);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

// Read an immutable txn-cell snapshot (read-only path used by CR).
__aicore__ inline void cam_v2_load_txn_cell(const __gm__ CamV2TxnCell* cell, CamV2TxnCell& out) {
    out.base_generation = asc_load_dev(const_cast<__gm__ uint64_t*>(
        reinterpret_cast<const __gm__ uint64_t*>(&cell->base_generation)));
    out.phase = asc_load_dev(const_cast<__gm__ uint32_t*>(
        reinterpret_cast<const __gm__ uint32_t*>(&cell->phase)));
    out.mode = asc_load_dev(const_cast<__gm__ uint32_t*>(
        reinterpret_cast<const __gm__ uint32_t*>(&cell->mode)));
    out.reserved_rounds = asc_load_dev(const_cast<__gm__ uint32_t*>(
        reinterpret_cast<const __gm__ uint32_t*>(&cell->reserved_rounds)));
    out.issued_round = asc_load_dev(const_cast<__gm__ uint32_t*>(
        reinterpret_cast<const __gm__ uint32_t*>(&cell->issued_round)));
    out.valid_tokens = asc_load_dev(const_cast<__gm__ uint32_t*>(
        reinterpret_cast<const __gm__ uint32_t*>(&cell->valid_tokens)));
    out.error = asc_load_dev(const_cast<__gm__ uint32_t*>(
        reinterpret_cast<const __gm__ uint32_t*>(&cell->error)));
}

}  // namespace afd::cam_v2::graph

#endif  // __CCE_IS_AICORE__
