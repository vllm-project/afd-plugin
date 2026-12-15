// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include "afd_native_capacity.h"
#include <cstdint>

namespace AfdNativeFfnPiecePlanConfig {
constexpr int32_t kAlignment = AfdNativeCapacity::kExpertRowsAlignment;
constexpr int32_t kReturnControlBytes = 512;
constexpr int32_t kResultWords = 6;
enum ResultWord { kStatus, kGeneration, kPieceIndex, kFinalPiece, kValidRows, kPhysicalRows };
enum ResultStatus : int64_t { kInvalid = -1, kCapacity = -2, kInactive = 0, kPlanned = 1 };
}

struct AfdNativeFfnPiecePlanTilingData {
    uint32_t rank;
    uint32_t qalloc;
};
