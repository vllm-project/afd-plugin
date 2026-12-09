// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "afd_native_ffn_active.hpp"
#include "kernel_operator.h"

namespace deep_ep::afd {

__aicore__ __forceinline__ __gm__ AfdPaWindowDirectory* pa_window_directory(GM_ADDR workspace)
{
    return reinterpret_cast<__gm__ AfdPaWindowDirectory*>(workspace + kAfdPaWindowDirectoryOffset);
}

__aicore__ __forceinline__ int32_t pa_window_index(GM_ADDR workspace, GM_ADDR view, uint64_t view_offset)
{
    const auto base = reinterpret_cast<uint64_t>(workspace);
    const auto address = reinterpret_cast<uint64_t>(view);
    if (base == 0 || address < base || address - base < view_offset) {
        return -1;
    }
    auto* directory = pa_window_directory(workspace);
    const auto stride = AscendC::ReadGmByPassDCache(&directory->stride_bytes);
    const auto count = AscendC::ReadGmByPassDCache(&directory->window_count);
    const auto relative = address - base - view_offset;
    if (stride == 0 || stride > UINT64_MAX / (kAfdPaWindowLimit - 1) || count == 0 || count > kAfdPaWindowLimit) {
        return -1;
    }
    #pragma unroll
    for (int32_t slot = 0; slot < kAfdPaWindowLimit; ++slot) {
        if (static_cast<uint64_t>(slot) < count && relative == static_cast<uint64_t>(slot) * stride) {
            return slot;
        }
    }
    return -1;
}

__aicore__ __forceinline__ void retire_ffn_window(GM_ADDR workspace, __gm__ AfdFfnActive* active, uint64_t generation)
{
    if (AscendC::GetBlockIdx() == 0) {
        const auto slot = AscendC::ReadGmByPassDCache(&active->transport_slot);
        if (slot < kAfdPaWindowLimit) {
            auto* directory = pa_window_directory(workspace);
            AscendC::WriteGmByPassDCache(&directory->retired_generation[slot], generation);
        }
    }
}

}  // namespace deep_ep::afd
