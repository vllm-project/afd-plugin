// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include <cstddef>
#include <cstdint>

#ifndef AFD_NATIVE_PA_CREDIT_FN
#define AFD_NATIVE_PA_CREDIT_FN
#endif

namespace deep_ep {
namespace afd {

constexpr std::size_t kAfdPaNativePayloadOffset = 12 * 1024 * 1024;

// Only the local A mutates this cache line. F publishes Done in the
// existing per-peer return records, after its final slice drains.
struct alignas(128) AfdPaSlotCredit {
    uint64_t reserved_generation;
    uint64_t credit_generation;
    uint64_t admitted_generation;
};

static_assert(sizeof(AfdPaSlotCredit) == 128, "PA slot credit occupies one aligned unit");

AFD_NATIVE_PA_CREDIT_FN constexpr bool can_reserve_pa_slot(uint64_t reserved, uint64_t credit, uint64_t requested)
{
    return requested != 0 && requested > reserved && reserved == credit;
}

AFD_NATIVE_PA_CREDIT_FN constexpr bool can_retire_pa_slot(uint64_t reserved, uint64_t credit, uint64_t requested,
                                                          uint32_t expected_f, uint32_t arrived_f)
{
    return requested != 0 && requested == reserved && requested > credit &&
        expected_f != 0 && (arrived_f & expected_f) == expected_f;
}

}  // namespace afd
}  // namespace deep_ep
