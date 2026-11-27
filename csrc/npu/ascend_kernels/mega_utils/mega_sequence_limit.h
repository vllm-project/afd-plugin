/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Define the bounded sequence-ring limit shared by host and device.
 * Create: 2026-11-17
 * Note: MIT covers this split-development code; see the repository LICENSE.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#pragma once
#include <stdint.h>

namespace AfdAsync {
constexpr int64_t SPLIT_SEQUENCE_MAX = 32;
// The count payload carries seven generation bits. The half-ring must exceed
// the two-generation skew allowed by the single input and output slots.
static_assert(SPLIT_SEQUENCE_MAX >= 6 && SPLIT_SEQUENCE_MAX <= 128 && SPLIT_SEQUENCE_MAX % 2 == 0,
              "Invalid split sequence ring");
}
