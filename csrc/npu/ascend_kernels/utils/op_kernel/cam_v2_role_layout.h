// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "afd_native_capacity.h"

namespace deep_ep::afd {

constexpr int kDaWindowTokens = 512;
constexpr uint32_t kDaWindowLimit = 3;
constexpr int64_t kRoleLayoutOffset = 9 * 1024 * 1024 + 32 * 1024;
constexpr int64_t kRoleWindowHeader = 12 * 1024 * 1024;
constexpr int64_t kRoleWindowAlignment = 2 * 1024 * 1024;
constexpr uint64_t kRoleLayoutVersion = 0x43414d563257494eULL;

struct alignas(128) RoleLayout {
    uint64_t version;
    uint64_t source_mask;
    uint64_t local_stride;
    uint64_t remote_stride;
    uint64_t window_count;
    uint64_t tokens_per_window;
    uint64_t dispatch_fp8;
    uint64_t routed_experts; // Zero in legacy raw workspaces.
    uint64_t dp_width;
};
static_assert(sizeof(RoleLayout) == 128);

// Check one physical window at a time. A DP spans contiguous A ranks.
#if defined(__CCE_IS_AICORE__)
__aicore__
#endif
inline bool CompleteDpGroups(uint32_t mask, uint32_t width)
{
    if (width == 0 || width > AfdNativeCapacity::kMaxSourceSlots) return false;
    const auto group = (1u << width) - 1u;
    while (mask) {
        if ((mask & group) && (mask & group) != group) return false;
        mask >>= width;
    }
    return true;
}

constexpr int CountRoleSources(unsigned mask)
{
    return mask == 0 ? 0 : (mask & 1) + CountRoleSources(mask >> 1);
}

constexpr int RoleSourceOrdinal(unsigned mask, int rank)
{
    return rank < 0 || rank >= AfdNativeCapacity::kMaxSourceSlots || !(mask & (1u << rank)) ? -1 :
        CountRoleSources(mask & ((1u << rank) - 1));
}

constexpr int64_t RolePayloadBytes(int ranks, bool source, bool pa, int source_count, bool fp8 = false,
    AfdNativeCapacity::Geometry model = AfdNativeCapacity::kFlash)
{
    return (pa ? AfdNativeCapacity::kPaCommunicationRoundTokens : kDaWindowTokens) *
        (source ? AfdNativeCapacity::PaDeviceReturnGroups(ranks, model) * AfdNativeCapacity::ReturnRecordBytes(model) :
         source_count * ((fp8 ? 1 : 2) * model.hidden +
                         AfdNativeCapacity::DispatchMetadataBytes(fp8, model)));
}

constexpr int64_t RoleWindowStride(int64_t payload)
{
    return kRoleWindowHeader + (payload + kRoleWindowAlignment - 1) /
        kRoleWindowAlignment * kRoleWindowAlignment;
}

constexpr bool IsRolePayloadBytes(int64_t bytes, int ranks, bool source, bool pa, bool fp8 = false,
    AfdNativeCapacity::Geometry model = AfdNativeCapacity::kFlash)
{
    return bytes > 0 && bytes % RolePayloadBytes(ranks, source, pa, 1, fp8, model) == 0 &&
        bytes / RolePayloadBytes(ranks, source, pa, 1, fp8, model) <= (source ? 1 : AfdNativeCapacity::SourceSlots(ranks));
}

// Combine has no activation format argument. Its input window is owned by
// the dispatch receiver and CS never infers the return format from it.
constexpr bool IsRoleInboxBytes(int64_t bytes, int ranks, bool pa,
    AfdNativeCapacity::Geometry model = AfdNativeCapacity::kFlash)
{
    return IsRolePayloadBytes(bytes, ranks, false, pa, false, model) ||
        IsRolePayloadBytes(bytes, ranks, false, pa, true, model);
}

// CR has no x argument. Its exact (unrounded) return tensor extent
// distinguishes the two compiled layouts without reading device memory.
// All callers additionally validate the mode-specific size.
constexpr AfdNativeCapacity::Geometry ReturnGeometry(int64_t bytes, int ranks)
{
    using namespace AfdNativeCapacity;
    return (bytes == PaDevicePayloadBytes(ranks, 0, false, kFlash41) ||
        IsRolePayloadBytes(bytes, ranks, true, false, false, kFlash41) ||
        IsRegisteredPayloadBytes(bytes, ranks, kFlash41)) ? kFlash41 : kFlash;
}

static_assert(kRoleLayoutOffset + sizeof(RoleLayout) < 10 * 1024 * 1024, "Role layout must fit in the shared workspace");
static_assert(kRoleLayoutOffset % alignof(RoleLayout) == 0, "Role layout alignment");

} // namespace deep_ep::afd
