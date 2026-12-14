// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include <cstdint>

namespace AfdNativeFfnQueueAuditConfig {
constexpr int kLanes = 64;
constexpr int kReportWords = 21;
constexpr int64_t kContextBytes = 36872;
}

struct AfdNativeFfnQueueAuditTilingData {
    uint32_t reserved = 0;
};
