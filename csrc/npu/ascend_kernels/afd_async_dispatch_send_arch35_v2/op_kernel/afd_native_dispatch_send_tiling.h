// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#ifndef AFD_NATIVE_DISPATCH_SEND_TILING_H
#define AFD_NATIVE_DISPATCH_SEND_TILING_H

#include <cstdint>

#include "afd_native_capacity.h"

struct AfdNativeDispatchSendTilingData {
    uint64_t generation;
    int32_t rank;
    int32_t numTokens;
    int32_t sfTokenStride;
    int32_t sfHiddenStride;
    uint32_t usePaSlot;
    uint32_t modelLayer;
    uint32_t paCommRoundTokens;
};

namespace AfdNativeDispatchSendConfig {
constexpr int32_t kFourRankBf16 = 1;
constexpr int32_t kFourRankFp8 = 2;
constexpr int32_t kEightRankBf16 = 3;
constexpr int32_t kEightRankFp8 = 4;
constexpr int32_t kMaxTokensPerRank = AfdNativeCapacity::kMaxTokensPerRank;
constexpr int32_t kExpertAlignment = AfdNativeCapacity::kExpertRowsAlignment;
constexpr int32_t kTopK = AfdNativeCapacity::kTopK;
constexpr int32_t kVecCores = AfdNativeCapacity::kVectorCores;
constexpr int32_t kNativeUbBytes = AfdNativeCapacity::kUbBytes;
constexpr int64_t kNativeWorkspaceBytes = 10 * 1024 * 1024;
constexpr int64_t kNativeContextBytes = 36872;
}  // namespace AfdNativeDispatchSendConfig

#endif  // AFD_NATIVE_DISPATCH_SEND_TILING_H
