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
    uint64_t dispatch_fp8; // Formerly reserved. Return rows are always BF16.
};
static_assert(sizeof(RoleLayout) == 128);

constexpr int CountRoleSources(unsigned mask)
{
    return mask == 0 ? 0 : (mask & 1) + CountRoleSources(mask >> 1);
}

constexpr int RoleSourceOrdinal(unsigned mask, int rank)
{
    return rank < 0 || rank >= 4 || !(mask & (1u << rank)) ? -1 :
        CountRoleSources(mask & ((1u << rank) - 1));
}

constexpr int64_t RolePayloadBytes(int ranks, bool source, bool pa, int source_count, bool fp8 = false)
{
    return (pa ? AfdNativeCapacity::kPaCommunicationRoundTokens : kDaWindowTokens) *
        (source ? AfdNativeCapacity::PaDeviceReturnGroups(ranks) * AfdNativeCapacity::kReturnRecordBytes :
         source_count * ((fp8 ? 1 : 2) * AfdNativeCapacity::kHidden +
                         AfdNativeCapacity::DispatchMetadataBytes(fp8)));
}

constexpr int64_t RoleWindowStride(int64_t payload)
{
    return kRoleWindowHeader + (payload + kRoleWindowAlignment - 1) /
        kRoleWindowAlignment * kRoleWindowAlignment;
}

constexpr bool IsRolePayloadBytes(int64_t bytes, int ranks, bool source, bool pa, bool fp8 = false)
{
    return bytes == RolePayloadBytes(ranks, source, pa, ranks / 2, fp8) ||
        bytes == RolePayloadBytes(ranks, source, pa, ranks / 4, fp8);
}

// Combine has no activation format argument. Its input window is owned by
// the dispatch receiver and CS never infers the return format from it.
constexpr bool IsRoleInboxBytes(int64_t bytes, int ranks, bool pa)
{
    return IsRolePayloadBytes(bytes, ranks, false, pa, false) ||
        IsRolePayloadBytes(bytes, ranks, false, pa, true);
}

static_assert(kRoleLayoutOffset + sizeof(RoleLayout) < 10 * 1024 * 1024, "Role layout must fit in the shared workspace");
static_assert(kRoleLayoutOffset % alignof(RoleLayout) == 0, "Role layout alignment");

} // namespace deep_ep::afd
