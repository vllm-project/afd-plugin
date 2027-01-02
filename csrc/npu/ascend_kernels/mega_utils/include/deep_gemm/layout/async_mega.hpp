/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Define AsyncMega slot addresses, ticket fields and per-rank workspaces.
 * Create: 2026-12-22
 * Note: MIT covers this AsyncMega code. See the repository LICENSE.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/layout/async_capacity.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::mega_moe::split {

// The HCCL address space has eight endpoints. The GEMM cursor sees the CP
// sources of one logical DP, while expert ownership remains fixed at EP4.
constexpr uint32_t kAttention = 4, kOwners = 4, kWorld = kAttention + kOwners;
constexpr uint32_t kSlots = 2, kLanes = kAttention * kSlots;
// Apply the bucketing threshold per A slot, before any FFN merge.
constexpr uint32_t kSendBucketMinTokens = 5120;
constexpr uint32_t kBucketWarp = 32;
constexpr uint32_t kBucketOrdinalBits = 20;
constexpr uint32_t kBucketOrdinalMask = (1u << kBucketOrdinalBits) - 1;
constexpr uint32_t kTicketWords = 5;
constexpr uint32_t kProfileWords = 32;  // Separate int64 record, never part of the peer window.
// VA035 CP1 reserves all eight sources even when a launch claims fewer.
constexpr uint32_t kMergeCapacity = kMaxMbt ? kLanes : 1;
template <uint32_t CP>
inline constexpr uint32_t kSources = CP == 1 ? kMergeCapacity : CP;
constexpr uint32_t kMaxSources = kMergeCapacity > kAttention ? kMergeCapacity : kAttention;
constexpr bool valid_width(uint32_t width) { return width == 1 || width == 2 || width == 4; }
// Keep the production 4K ticket layout. Wider builds also encode the merged
// group row count, up to 8 * 65536. Generation always occupies bits 32..63.
constexpr uint32_t kMaxRows = kCapacity * kMaxSources;
constexpr uint32_t kRowBits = kMaxRows <= UINT16_MAX ? 16 : (kMaxRows < (1u << 19) ? 19 : 20);
constexpr uint32_t kRowMask = (1u << kRowBits) - 1;
static_assert(kCapacity > 0 && kCapacity <= 65536 && kMaxRows <= kRowMask);
// Dense weight-table indices occupy all the tag bits between rows and generation.
constexpr uint32_t kMaxLayers = 1u << (32 - kRowBits);
static_assert(kNumAIVs % kOwners == 0);

// Lane identity is implicit in each doorbell. Exact equality includes the
// layer and row count, even when the two DBO slots issue the same generation.
constexpr __aicore__ uint64_t ticket(uint32_t generation, uint32_t layer, uint32_t rows) {
    return (uint64_t{generation} << 32) | (layer << kRowBits) | rows;
}
constexpr __aicore__ uint32_t generation(uint64_t value) { return value >> 32; }
constexpr __aicore__ uint32_t layer(uint64_t value) { return static_cast<uint32_t>(value) >> kRowBits; }
constexpr __aicore__ uint32_t rows(uint64_t value) { return value & kRowMask; }

// Each A slot already reserves one Native DG prefix array. One cache sector
// per F avoids shared writes. The low bits hold an exclusive local expert
// bound instead of rows. Generation and layer identify the original member.
static_assert(kOwners <= layout::kNumMaxRanks);
constexpr __aicore__ uint64_t expert_prefix(uint64_t tag, uint32_t end) {
    return (tag & ~uint64_t{kRowMask}) | end;
}

// Logical queue order: (DP, slot). Physical order: (A rank, slot).
template <uint32_t CP>
constexpr __aicore__ uint32_t physical_lane(uint32_t logical, uint32_t member) {
    return ((logical / kSlots) * CP + member) * kSlots + logical % kSlots;
}

struct alignas(kL2SectorBytes) Flag { uint64_t value; };

struct Control {
    Flag done[kSlots][kOwners];  // A: all writes and input reads retired
    Flag posted[kLanes];        // F: producer owns one cell until its matching done
    Flag closed[kAttention];
    Flag consumed[kLanes];      // F: physical tags retained for per-member acknowledgements
    Flag claim_step;
    uint64_t selected;          // anchor generation, common layer, sum of member rows
    uint32_t lane;              // logical CP queue or packed dynamic selection
    uint32_t next;
};

constexpr uint64_t kStart = aligned(sizeof(Control), 512ull);

// Construct the same layout at endpoint creation and in the specialized kernel.
// The A and F workspaces share one registration size across all widths.
struct Geometry {
    uint32_t hidden, intermediate, experts, topk;

    constexpr __aicore__ uint32_t local() const { return experts / kOwners; }
    // Send reserves metadata for the full compiled slot, even for short batches.
    constexpr __aicore__ uint32_t bucket_stripe() const {
        return ((kCapacity + kNumAIVs - 1) / kNumAIVs) * topk;
    }
    constexpr __aicore__ uint32_t bucket_words() const {
        // Two expert arrays, two warp arrays and four per-route arrays per AIV.
        return 2 * (experts + kBucketWarp) + 4 * bucket_stripe();
    }
    constexpr __aicore__ bool valid() const {
        return experts > 0 && experts % kNumAIVs == 0 && experts <= layout::kNumDispatchThreads &&
               kMaxSources * local() <= layout::kNumMaxExperts &&
               hidden > 0 && hidden % (layout::BLOCK_N * kNumLocalityDomains) == 0 &&
               intermediate >= 512 && intermediate % layout::BLOCK_N == 0 &&
               topk > 0 && topk <= 32 && uint64_t{kMaxSources} * kCapacity * topk <= layout::kCountValueMask &&
               uint64_t{2} * (topk + 1) * hidden * sizeof(uint16_t) <= UBSizeBytes;
    }
    constexpr __aicore__ layout::Workspace attention() const {
        return layout::Workspace{{1, 1, 1, kCapacity, topk, hidden, intermediate}};
    }
    template <uint32_t CP>
    constexpr __aicore__ layout::Workspace ffn() const {
        return layout::Workspace{{kSources<CP>, kSources<CP> * local(), 0, kCapacity, topk, hidden, intermediate}};
    }
    constexpr __aicore__ uint64_t inbox_bytes() const {
        return aligned(local() * sizeof(uint32_t), kL2SectorBytes) +
               aligned(uint64_t{local()} * kCapacity * topk * sizeof(uint64_t), kL2SectorBytes);
    }
    constexpr __aicore__ uint64_t a_bytes() const {
        return kStart + kSlots * attention().num_aligned_bytes;
    }
    template <uint32_t CP>
    constexpr __aicore__ uint64_t f_bytes() const {
        return kStart + ffn<CP>().num_aligned_bytes + kLanes * inbox_bytes();
    }
    constexpr __aicore__ uint64_t bytes() const {
        const auto f = f_bytes<1>() > f_bytes<4>() ? f_bytes<1>() : f_bytes<4>();
        return aligned(a_bytes() > f ? a_bytes() : f, 2ull << 20);
    }
};

// The generated source names the shape before including any operator header.
// There is no process-global model shape in the host extension.
#ifdef AFD_DG_GEOMETRY
constexpr Geometry kGeometry{AFD_DG_GEOMETRY};
static_assert(kGeometry.valid());
constexpr uint32_t kLocal = kGeometry.local(), kExperts = kGeometry.experts;
constexpr uint32_t kHidden = kGeometry.hidden, kIntermediate = kGeometry.intermediate;
constexpr uint32_t kTopK = kGeometry.topk, kRoutes = kCapacity * kTopK;
constexpr auto kA = kGeometry.attention();
template <uint32_t CP>
inline constexpr auto kF = kGeometry.ffn<CP>();

// Separate per-lane metadata from F's reusable computation scratch. Even a
// duplicate expert in every slot of every row fits (masked -1 is not routed).
struct Inbox {
    alignas(kL2SectorBytes) uint32_t count[kLocal];
    alignas(kL2SectorBytes) uint64_t record[kLocal][kRoutes];
};

static_assert(sizeof(Inbox) == kGeometry.inbox_bytes());
template <uint32_t CP>
inline constexpr uint64_t kInboxOffset = kStart + kF<CP>.num_aligned_bytes;
static_assert(kGeometry.f_bytes<1>() <= kGeometry.bytes() &&
              kGeometry.f_bytes<2>() <= kGeometry.bytes() &&
              kGeometry.f_bytes<4>() <= kGeometry.bytes());
constexpr __aicore__ uint64_t slot_offset(uint32_t slot) {
    return kStart + slot * kA.num_aligned_bytes;
}

#ifdef __CCE__
using GM = __gm__ uint8_t*;
__aicore__ inline GM local_base(layout::SymBuffer sym) {
    return __builtin_bit_cast(GM, static_cast<uint64_t>(sym.base));
}
__aicore__ inline GM peer(layout::SymBuffer sym, uint32_t rank) {
    const auto offset = asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(sym.offsets) + rank);
    return __builtin_bit_cast(GM, static_cast<uint64_t>(sym.base) + offset);
}
__aicore__ inline __gm__ Control* control(GM base) {
    return reinterpret_cast<__gm__ Control*>(base);
}
template <uint32_t CP>
__aicore__ inline __gm__ Inbox* inbox(GM base, uint32_t lane) {
    return reinterpret_cast<__gm__ Inbox*>(base + kInboxOffset<CP>) + lane;
}
#endif
#endif // AFD_DG_GEOMETRY

} // namespace deep_gemm::mega_moe::split
