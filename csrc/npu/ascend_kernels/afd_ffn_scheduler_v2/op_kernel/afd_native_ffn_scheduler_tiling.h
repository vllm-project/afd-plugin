// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include <cstdint>

struct AfdNativeFfnSchedulerTilingData {
    uint32_t physicalRanks;
    uint32_t expectedSources;
    uint32_t daRowsCapacity;
    uint32_t modelLayerCount;
};
