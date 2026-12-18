// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "kernel_operator.h"
#define AFD_NATIVE_PA_CREDIT_FN __aicore__
#include "afd_native_pa_credit.hpp"
#undef AFD_NATIVE_PA_CREDIT_FN
#include "afd_native_dispatch_protocol.hpp"
#include "afd_native_ffn_active.hpp"
#include "afd_native_pa_window_device.hpp"
#include "afd_native_return_protocol.hpp"
#include <deep_ep/layout/common/context.hpp>

namespace deep_ep::afd {

template <int Ranks, bool MatchPaViewsOnce = false>
__aicore__ __forceinline__ bool pa_slot_views_match(GM_ADDR payload, GM_ADDR return_control, GM_ADDR device_context,
    int32_t rank, GM_ADDR workspace = nullptr)
{
    constexpr auto kReturnOffset = kAfdFfnWorkspaceBytes + sizeof(AfdDispatchControl);
    if (device_context == nullptr || rank < 0 || rank >= FfnStart<Ranks>()) {
        return false;
    }
    if constexpr (MatchPaViewsOnce) {
        // The normalized addresses coincide exactly when both views name the same window.
        // Apply the unchanged directory membership check once after proving that identity.
        const auto payload_address = reinterpret_cast<uint64_t>(payload);
        const auto return_address = reinterpret_cast<uint64_t>(return_control);
        if (payload_address < kAfdPaNativePayloadOffset || return_address < kReturnOffset ||
            payload_address - kAfdPaNativePayloadOffset != return_address - kReturnOffset) {
            return false;
        }
    }
    auto* context = reinterpret_cast<__gm__ layout::DeviceContext*>(device_context);
    const auto base = AscendC::ReadGmByPassDCache(&context->scaleup_peer_ptrs[rank]);
    if (base == 0 || (workspace != nullptr && reinterpret_cast<uint64_t>(workspace) != base)) {
        return false;
    }
    const auto anchor = reinterpret_cast<GM_ADDR>(base);
    if constexpr (MatchPaViewsOnce) {
        return pa_window_index(anchor, return_control, kReturnOffset) >= 0;
    }
    const auto return_slot = pa_window_index(anchor, return_control, kReturnOffset);
    return return_slot >= 0 && return_slot == pa_window_index(anchor, payload, kAfdPaNativePayloadOffset);
}

__aicore__ __forceinline__ __gm__ AfdPaSlotCredit* pa_slot_credit(GM_ADDR return_control)
{
    return reinterpret_cast<__gm__ AfdPaSlotCredit*>(return_control + sizeof(AfdReturnControl));
}

template <bool Receiving, int64_t Ranks>
__aicore__ __forceinline__ bool admit_pa_slot(__gm__ AfdPaSlotCredit* slot,
    const __gm__ AfdReturnControl* return_control, uint64_t generation, uint32_t expected_f = 0)
{
    if (AscendC::GetBlockIdx() == 0) {
        const auto reserved = AscendC::ReadGmByPassDCache(&slot->reserved_generation);
        const auto credit = AscendC::ReadGmByPassDCache(&slot->credit_generation);
        bool admitted;
        if constexpr (Receiving) {
            static_assert(AfdNativeCapacity::ValidWorld(Ranks), "Invalid credit geometry");
            uint32_t arrived = 0;
            #pragma unroll
            for (int peer = 0; peer < FfnCount<Ranks>(); ++peer) {
                const uint32_t bit = 1u << peer;
                if ((expected_f & bit) != 0 && AscendC::ReadGmByPassDCache(
                        const_cast<__gm__ uint64_t*>(&return_control->source[peer % 4].sector[peer / 4].generation)) == generation) {
                    arrived |= bit;
                }
            }
            constexpr uint32_t kAllF = (1u << (FfnCount<Ranks>())) - 1;
            admitted = expected_f == kAllF && can_retire_pa_slot(reserved, credit, generation, expected_f, arrived);
        } else {
            admitted = can_reserve_pa_slot(reserved, credit, generation);
            if (admitted) {
                AscendC::WriteGmByPassDCache(&slot->reserved_generation, generation);
            }
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::WriteGmByPassDCache(&slot->admitted_generation, admitted ? generation : uint64_t{0});
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::SyncAll<true>();
    return generation != 0 && AscendC::ReadGmByPassDCache(&slot->admitted_generation) == generation;
}

// Invoke after Native CR has issued its final MTE3 store on each AIV.
__aicore__ __forceinline__ void retire_pa_slot(__gm__ AfdPaSlotCredit* slot, uint64_t generation)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::SyncAll<true>();
    if (AscendC::GetBlockIdx() == 0) {
        AscendC::WriteGmByPassDCache(&slot->credit_generation, generation);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
}

}  // namespace deep_ep::afd
