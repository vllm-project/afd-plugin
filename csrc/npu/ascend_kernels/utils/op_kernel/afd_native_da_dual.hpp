// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "afd_native_dispatch_protocol.hpp"
#include "afd_native_ffn_active.hpp"
#include "afd_native_pa_window_device.hpp"
#include "kernel_operator.h"

namespace deep_ep::afd {

constexpr int32_t kDaDualTransportSlot = -2;
constexpr uint64_t kDaDualTransportTag = static_cast<uint64_t>(kDaDualTransportSlot);
// Keep the candidate separate from the existing cycle and CS pause records.
constexpr std::size_t kDaDualOffset = kAfdFfnActiveOffset + 16384;

struct alignas(128) AfdDaDual {
    uint64_t generations[kAfdMaxPhysicalRanks];
    uint64_t base_slot;
};

static_assert(kDaDualOffset + sizeof(AfdDaDual) <= kAfdFfnWorkspaceBytes);

__aicore__ __forceinline__ __gm__ AfdDaDual* da_dual(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ AfdDaDual*>(workspace + kDaDualOffset);
}

__aicore__ __forceinline__ uint64_t da_dual_stride(GM_ADDR workspace)
{
    auto* directory = pa_window_directory(workspace);
    const auto slots = AscendC::ReadGmByPassDCache(&directory->window_count);
    if (slots == 0 || slots > kAfdPaWindowLimit ||
        AscendC::ReadGmByPassDCache(&directory->pa_device_rounds) != 0) {
        return 0;
    }
    for (uint32_t slot = 0; slot < slots; ++slot) {
        if (AscendC::ReadGmByPassDCache(&directory->mode[slot]) == kAfdWindowPa) return 0;
    }
    const auto stride = AscendC::ReadGmByPassDCache(&directory->stride_bytes);
    return stride > kAfdFfnWorkspaceBytes + sizeof(AfdDispatchControl) && stride % 128 == 0 ? stride : 0;
}

template <int Ranks>
__aicore__ __forceinline__ bool valid_da_window_selection(GM_ADDR workspace, uint64_t base, uint32_t members)
{
    const auto slots = AscendC::ReadGmByPassDCache(&pa_window_directory(workspace)->window_count);
    if (slots == 2) return base == 0 && (static_cast<uint64_t>(members) >> Ranks) == 0;
    return slots >= 1 && slots <= kAfdPaWindowLimit && base < slots && (members >> (Ranks / 2)) == 0;
}

template <int Ranks>
__aicore__ __forceinline__ __gm__ AfdDispatchSource& da_dual_source(
    __gm__ AfdDispatchControl* control, int member, uint64_t stride)
{
    auto* address = reinterpret_cast<__gm__ uint8_t*>(control) + (member / (Ranks / 2)) * stride;
    return reinterpret_cast<__gm__ AfdDispatchControl*>(address)->source[member % (Ranks / 2)];
}

template <int Ranks>
__aicore__ __forceinline__ bool read_da_dual_active(__gm__ AfdFfnActive* active, uint64_t required,
    uint32_t& mask, uint64_t& generation)
{
    if (AscendC::ReadGmByPassDCache(&active->phase) != required) {
        return false;
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    const auto selected = AscendC::ReadGmByPassDCache(&active->mask);
    generation = AscendC::ReadGmByPassDCache(&active->generation);
    mask = static_cast<uint32_t>(selected);
    return selected != 0 && selected < (uint64_t{1} << Ranks) && generation != 0 &&
        AscendC::ReadGmByPassDCache(&active->transport_slot) == kDaDualTransportTag;
}

}  // namespace deep_ep::afd
