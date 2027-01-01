#ifndef AFD_CAM_V2_GRAPH_TXN_HPP
#define AFD_CAM_V2_GRAPH_TXN_HPP

// SPDX-License-Identifier: Apache-2.0
// Additive, ABI-safe device-side transaction state for Phase 3 CAM V2
// Graph Replay (TP=1, PCP=1, A-side DP, F-side EP, PD disaggregation).
//
// Does NOT modify AfdNativeDispatchSendTilingData, AfdNativeCombineRecvTilingData,
// AfdReturnControl (512B), AfdPaSlotCredit (128B), or AfdPaDeviceRoundLedger
// (offset 640).

#include <cstdint>

namespace afd::cam_v2::graph {

static constexpr uint64_t kCamV2GraphTxnAbiVersion = 1;
static constexpr uint32_t kCamV2TxnModeNone = 0;
static constexpr uint32_t kCamV2TxnModeDa = 1;
static constexpr uint32_t kCamV2TxnModePa = 2;

static constexpr uint32_t kCamV2TxnPhaseEmpty = 0;
static constexpr uint32_t kCamV2TxnPhaseReady = 1;
static constexpr uint32_t kCamV2TxnPhaseError = 2;

static constexpr uint32_t kCamV2TxnErrNone = 0;
static constexpr uint32_t kCamV2TxnErrTokenOverflow = 1;
static constexpr uint32_t kCamV2TxnErrInvalidRange = 2;
static constexpr uint32_t kCamV2TxnErrNotArmed = 3;
static constexpr uint32_t kCamV2TxnErrGenExhausted = 4;

static constexpr uint64_t kCamV2MaxGeneration =
    static_cast<uint64_t>(0x7FFFFFFFFFFFFFFFULL);

// One CamV2IssueDomain per local A-side issuer (DA and PA share the same
// monotonic cursor so no two in-flight transactions on the same source can
// ever collide). Shared across Eager, Warmup, Capture, and Replay — NO
// separate warmup/capture generation band.
struct alignas(128) CamV2IssueDomain {
    uint64_t next_generation;
    uint8_t pad[120];
};
static_assert(sizeof(CamV2IssueDomain) == 128, "CamV2IssueDomain must be 128B");

// One immutable-per-transaction snapshot per registered slot/window.
// DS publishes the snapshot. CR retains its generation and retires the phase
// only after all AIVs finish. Admission errors prevent reuse.
struct alignas(128) CamV2TxnCell {
    uint64_t base_generation;
    uint32_t phase;
    uint32_t mode;
    uint32_t reserved_rounds;
    uint32_t issued_round;
    uint32_t valid_tokens;
    uint32_t error;
    uint8_t pad[96];
};
static_assert(sizeof(CamV2TxnCell) == 128, "CamV2TxnCell must be 128B");

inline constexpr uint64_t cam_v2_pa_round_count(uint32_t num_tokens, uint32_t round_tokens) {
    if (round_tokens == 0) {
        return 0;
    }
    return num_tokens == 0 ? 1ULL : (1ULL + static_cast<uint64_t>(num_tokens - 1) / round_tokens);
}

inline constexpr bool cam_v2_valid_pa_base(uint64_t base, uint64_t reserved_rounds) {
    return base != 0 && reserved_rounds != 0 &&
           base <= kCamV2MaxGeneration - (reserved_rounds - 1);
}

inline void cam_v2_arm_issue_domain(CamV2IssueDomain& domain) {
    // Must only be called when the domain is quiescent (initial arm or explicit
    // owner re-arm). Never call blindly on error.
    domain.next_generation = 1;
}

inline void cam_v2_reset_txn_cell(CamV2TxnCell& cell) {
    cell.base_generation = 0;
    cell.phase = kCamV2TxnPhaseEmpty;
    cell.mode = kCamV2TxnModeNone;
    cell.reserved_rounds = 0;
    cell.issued_round = 0;
    cell.valid_tokens = 0;
    cell.error = kCamV2TxnErrNone;
}

// Host-side atomic CAS simulation (AscendC device kernel uses GM atomic CAS /
// bypass-DCache release/acquire in the owning control AIV).
inline uint64_t cam_v2_claim_range(CamV2IssueDomain& domain, uint64_t count) {
    if (count == 0 || domain.next_generation == 0) {
        return 0;
    }
    const uint64_t base = domain.next_generation;
    if (base > kCamV2MaxGeneration - (count - 1)) {
        return 0;
    }
    domain.next_generation = base + count;
    return base;
}

inline uint64_t cam_v2_reserve_da_txn(
    CamV2IssueDomain& domain,
    CamV2TxnCell& cell,
    uint32_t valid_tokens,
    uint32_t capacity) {
    if (valid_tokens > capacity) {
        cell.base_generation = 0;
        cell.phase = kCamV2TxnPhaseError;
        cell.mode = kCamV2TxnModeDa;
        cell.reserved_rounds = 0;
        cell.issued_round = 0;
        cell.valid_tokens = valid_tokens;
        cell.error = kCamV2TxnErrTokenOverflow;
        return 0;
    }
    if (domain.next_generation == 0) {
        cell.phase = kCamV2TxnPhaseError;
        cell.error = kCamV2TxnErrNotArmed;
        return 0;
    }
    const uint64_t gen = cam_v2_claim_range(domain, 1);
    if (gen == 0) {
        cell.phase = kCamV2TxnPhaseError;
        cell.error = kCamV2TxnErrGenExhausted;
        return 0;
    }
    cell.base_generation = gen;
    cell.mode = kCamV2TxnModeDa;
    cell.reserved_rounds = 1;
    cell.issued_round = 0;
    cell.valid_tokens = valid_tokens;
    cell.error = kCamV2TxnErrNone;
    cell.phase = kCamV2TxnPhaseReady;
    return gen;
}

inline uint64_t cam_v2_reserve_pa_txn(
    CamV2IssueDomain& domain,
    CamV2TxnCell& cell,
    uint32_t valid_tokens,
    uint32_t capacity,
    uint32_t round_tokens) {
    if (valid_tokens > capacity) {
        cell.base_generation = 0;
        cell.phase = kCamV2TxnPhaseError;
        cell.mode = kCamV2TxnModePa;
        cell.reserved_rounds = 0;
        cell.issued_round = 0;
        cell.valid_tokens = valid_tokens;
        cell.error = kCamV2TxnErrTokenOverflow;
        return 0;
    }
    const uint64_t reserved = cam_v2_pa_round_count(capacity, round_tokens);
    if (reserved == 0 || round_tokens == 0) {
        cell.phase = kCamV2TxnPhaseError;
        cell.error = kCamV2TxnErrInvalidRange;
        return 0;
    }
    if (domain.next_generation == 0) {
        cell.phase = kCamV2TxnPhaseError;
        cell.error = kCamV2TxnErrNotArmed;
        return 0;
    }
    const uint64_t base = cam_v2_claim_range(domain, reserved);
    if (!cam_v2_valid_pa_base(base, reserved)) {
        cell.phase = kCamV2TxnPhaseError;
        cell.error = kCamV2TxnErrGenExhausted;
        return 0;
    }
    cell.base_generation = base;
    cell.mode = kCamV2TxnModePa;
    cell.reserved_rounds = static_cast<uint32_t>(reserved);
    cell.issued_round = 0;
    cell.valid_tokens = valid_tokens;
    cell.error = kCamV2TxnErrNone;
    cell.phase = kCamV2TxnPhaseReady;
    return base;
}

inline uint64_t cam_v2_expected_gen_for_round(const CamV2TxnCell& cell, uint32_t round_idx) {
    if (cell.phase != kCamV2TxnPhaseReady || cell.base_generation == 0) {
        return 0;
    }
    if (round_idx >= cell.reserved_rounds) {
        return 0;
    }
    return cell.base_generation + static_cast<uint64_t>(round_idx);
}

inline bool cam_v2_verify_return_sectors(
    uint64_t expected_gen,
    uint32_t expected_f_mask,
    const uint64_t* sector_gens,
    uint32_t f_count) {
    if (expected_gen == 0 || expected_f_mask == 0 || sector_gens == nullptr) {
        return false;
    }
    for (uint32_t f = 0; f < f_count; ++f) {
        if ((expected_f_mask & (1U << f)) == 0) {
            continue;
        }
        if (sector_gens[f] != expected_gen) {
            return false;
        }
    }
    return true;
}

}  // namespace afd::cam_v2::graph

#endif  // AFD_CAM_V2_GRAPH_TXN_HPP
