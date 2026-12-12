// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "afd_native_ffn_active.hpp"
#include "afd_native_pa_window_device.hpp"
#include "kernel_operator.h"
#include <deep_ep/layout/common/context.hpp>
#include <deep_ep/layout/ep/workspace.hpp>

namespace deep_ep::afd {

static_assert(sizeof(layout::EPSignals) == kAfdFfnWorkspaceBytes, "Native workspace extent");
static_assert(offsetof(layout::EPSignals, lb_prepare_signals) + sizeof(layout::LBPrepareSignals) <=
    kAfdFfnActiveOffset, "F-local scheduler state must not overlap Native signals");

__aicore__ __forceinline__ __gm__ AfdFfnActive* ffn_active(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ AfdFfnActive*>(workspace + kAfdFfnActiveOffset);
}

template <int Ranks>
__aicore__ __forceinline__ bool read_ffn_active(
    __gm__ AfdFfnActive* active, uint64_t required_phase, uint32_t& mask, uint64_t& generation)
{
    if (AscendC::ReadGmByPassDCache(&active->phase) != required_phase) {
        return false;
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    const auto selected = AscendC::ReadGmByPassDCache(&active->mask);
    generation = AscendC::ReadGmByPassDCache(&active->generation);
    mask = static_cast<uint32_t>(selected);
    return selected != 0 && selected < (1u << (Ranks / 2)) && generation != 0;
}

__aicore__ __forceinline__ void publish_ffn_phase(__gm__ AfdFfnActive* active, uint64_t phase)
{
    if (AscendC::GetBlockIdx() == 0) {
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::WriteGmByPassDCache(&active->phase, phase);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
}

__aicore__ __forceinline__ void report_invalid_ffn_active(GM_ADDR device_context)
{
    if (AscendC::GetBlockIdx() == 0) {
        const auto* context = reinterpret_cast<const __gm__ layout::DeviceContext*>(device_context);
        auto* status = layout::DeviceContext::get_error_status(*context);
        if (status != nullptr) {
            AscendC::WriteGmByPassDCache(&status->code, static_cast<uint32_t>(layout::kInvalidCommMetadata));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
    }
}

}  // namespace deep_ep::afd
