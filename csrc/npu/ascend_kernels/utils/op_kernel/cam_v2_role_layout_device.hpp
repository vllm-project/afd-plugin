// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "kernel_operator.h"
#include "cam_v2_role_layout.h"

namespace deep_ep::afd {

// A's return allocation has identical length for BF16 and FP8. Check the
// local owner's negotiated format before the first remote write or claim.
__aicore__ inline bool role_format_matches(__gm__ void* workspace, bool fp8)
{
    auto* layout = reinterpret_cast<__gm__ RoleLayout*>(
        reinterpret_cast<__gm__ uint8_t*>(workspace) + kRoleLayoutOffset);
    return AscendC::ReadGmByPassDCache(&layout->version) != kRoleLayoutVersion ||
        AscendC::ReadGmByPassDCache(&layout->dispatch_fp8) == static_cast<uint64_t>(fp8);
}

__aicore__ inline RoleLayout read_role_layout(__gm__ void* workspace)
{
    auto* words = reinterpret_cast<__gm__ RoleLayout*>(
        reinterpret_cast<__gm__ uint8_t*>(workspace) + kRoleLayoutOffset);
    RoleLayout layout{};
    layout.version = AscendC::ReadGmByPassDCache(&words->version);
    if (layout.version == kRoleLayoutVersion) {
        layout.source_mask = AscendC::ReadGmByPassDCache(&words->source_mask);
        layout.local_stride = AscendC::ReadGmByPassDCache(&words->local_stride);
        layout.remote_stride = AscendC::ReadGmByPassDCache(&words->remote_stride);
        layout.window_count = AscendC::ReadGmByPassDCache(&words->window_count);
        layout.tokens_per_window = AscendC::ReadGmByPassDCache(&words->tokens_per_window);
    }
    return layout;
}

__aicore__ inline int role_source_ordinal(unsigned mask, int source)
{
    if (mask == 0) {
        return source;
    }
    const auto actual = mask & ((1u << source) - 1);
    return (actual & 1) + ((actual >> 1) & 1) + ((actual >> 2) & 1);
}

} // namespace deep_ep::afd
