// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "afd_native_ffn_active.hpp"

namespace deep_ep::afd {

constexpr std::size_t kAfdCsPauseOffset = kAfdFfnActiveOffset + 4096;
constexpr uint64_t kAfdCsPauseMagic = 0x4353504155534531ULL;
constexpr uint64_t kAfdCsPauseWaitCycles = 10'000'000'000ULL;

enum AfdCsPauseStage : uint64_t {
    kAfdCsBeforeDoorbell = 1,
    kAfdCsAfterDoorbell = 2,
    kAfdCsAfterDrain = 3,
};

struct alignas(kAfdFfnActiveAlignment) AfdCsPause {
    uint64_t magic;
    uint64_t generation;
    uint64_t stage;
    uint64_t core;
    uint64_t release;
    uint64_t entered;
    uint64_t timed_out;
    uint64_t entered_cycle;
    uint64_t exited_cycle;
    uint64_t sq_address;
    uint64_t wqe_address;
    uint64_t old_head;
    uint64_t new_head;
    uint64_t header_before;
    uint64_t header_after;
    uint64_t exited;
};

static_assert(kAfdCsPauseOffset >= kAfdFfnDaTrialOffset + sizeof(AfdFfnDaTrialPrefixes));
static_assert(kAfdCsPauseOffset + sizeof(AfdCsPause) <= kAfdFfnWorkspaceBytes);
static_assert(sizeof(AfdCsPause) == kAfdFfnActiveAlignment);

}  // namespace deep_ep::afd
