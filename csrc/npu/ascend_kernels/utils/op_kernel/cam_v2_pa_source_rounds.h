// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "cam_v2_role_layout.h"

#if defined(__CCE_IS_AICORE__)
#define AFD_CAM_V2_ROUND_FN __aicore__
#else
#define AFD_CAM_V2_ROUND_FN
#endif

namespace deep_ep::afd {

// Each TP1 rank is its own PA group. All groups share the one F execution lease.
struct PaSourceRound {
    uint64_t generation;
    uint64_t base;
    uint64_t round;
    uint64_t tokens;
    uint64_t quantum;
    uint64_t layer;
};

struct alignas(128) PaIndependentRounds {
    uint64_t enabled;
    PaSourceRound last_pick[AfdNativeCapacity::kMaxSourceSlots];
};

constexpr auto kPaIndependentRoundsOffset = kRoleLayoutOffset + sizeof(RoleLayout);
constexpr uint64_t kPaIndependentRoundsMode = 0x43414d5041445032ULL;

static_assert(kPaIndependentRoundsOffset % alignof(PaIndependentRounds) == 0);
static_assert(kPaIndependentRoundsOffset + sizeof(PaIndependentRounds) < 10 * 1024 * 1024);

AFD_CAM_V2_ROUND_FN constexpr bool HasNextPaSourceRound(const PaSourceRound& previous)
{
    return previous.generation != 0 && (previous.round + 1) * previous.quantum < previous.tokens;
}

AFD_CAM_V2_ROUND_FN constexpr bool CanAdmitPaSourceRound(
    const PaSourceRound& previous, const PaSourceRound& ready, uint64_t rows, uint32_t layers)
{
    using namespace AfdNativeCapacity;
    if (ready.generation <= previous.generation || !ValidPaRoundTokens(ready.quantum) ||
        !ValidPaBaseGeneration(ready.base, static_cast<int32_t>(ready.quantum)) ||
        ready.tokens > kPaMaxMicrobatchTokens || ready.generation < ready.base ||
        ready.generation - ready.base != ready.round ||
        ready.round >= static_cast<uint64_t>(PaRoundCount(ready.tokens, ready.quantum)) ||
        (layers != 0 && ready.layer >= layers)) {
        return false;
    }

    if (HasNextPaSourceRound(previous)) {
        if (ready.base != previous.base || ready.round != previous.round + 1 ||
            ready.quantum != previous.quantum || ready.tokens != previous.tokens ||
            ready.layer != previous.layer) {
            return false;
        }
    } else if (ready.round != 0 || (previous.generation != 0 &&
        (ready.base <= previous.base || ready.base - previous.base <
            static_cast<uint64_t>(PaReservedRoundCount(previous.quantum))))) {
        return false;
    }

    const auto remaining = ready.tokens - ready.round * ready.quantum;
    const auto limit = remaining < ready.quantum ? remaining : ready.quantum;
    return rows <= limit;
}

} // namespace deep_ep::afd

#undef AFD_CAM_V2_ROUND_FN
