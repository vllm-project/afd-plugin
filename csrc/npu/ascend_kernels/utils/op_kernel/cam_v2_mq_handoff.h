// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once
#include "cam_v2_selected_window.h"
#include "afd_native_ffn_active.hpp"

namespace cam_v2 {
constexpr uint64_t kHandoffMagic = 0x43414d56324d5131ULL;
constexpr std::size_t kHandoffOffset = deep_ep::afd::kAfdFfnActiveOffset + 65536;
struct alignas(128) Handoff {
    SelectedWindow selected;
    uint64_t magic;
    uint64_t layer_limit;
    uint64_t da_rows;
};
static_assert(kHandoffOffset % alignof(Handoff) == 0);
static_assert(kHandoffOffset + sizeof(Handoff) <= deep_ep::afd::kAfdFfnWorkspaceBytes);
}  // namespace cam_v2
