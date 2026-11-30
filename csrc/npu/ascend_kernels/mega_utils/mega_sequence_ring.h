/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Compare current and preceding generations in the split sequence ring.
 * Create: 2026-11-17
 * Note: MIT covers this split-development code; see the repository LICENSE.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#pragma once
#include "mega_sequence_limit.h"

namespace AfdAsync {
__aicore__ inline bool SplitSequenceReached(uint32_t observed, uint32_t current, bool previous)
{
    constexpr uint32_t limit = static_cast<uint32_t>(SPLIT_SEQUENCE_MAX);
    // Zero exists only before the first publication. A wait for generation 2's
    // predecessor forces this word off zero before generation 1 can recur.
    if (observed == 0U) { return previous && current == 1U; }
    uint32_t target = current;
    if (previous) { target = current == 1U ? limit : current - 1U; }
    return (observed + limit - target) % limit < limit / 2U;
}
}
