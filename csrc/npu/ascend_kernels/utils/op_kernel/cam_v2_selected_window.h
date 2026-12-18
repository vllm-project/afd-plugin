// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "afd_native_capacity.h"

namespace cam_v2 {

enum SelectionState : uint64_t { SelectedByDevice = 0, Approved = 1, ContinuePa = 2 };

struct alignas(128) SelectedWindow {
    uint64_t state;
    uint64_t generation;      // max(generation of participating members)
    uint64_t member_mask;
    uint64_t model_layer;
    uint64_t members[AfdNativeCapacity::kMaxMembers];      // one generation per physical source/window bit
    uint64_t da_base_slot;
};
static_assert(sizeof(SelectedWindow) == 384);

} // namespace cam_v2
