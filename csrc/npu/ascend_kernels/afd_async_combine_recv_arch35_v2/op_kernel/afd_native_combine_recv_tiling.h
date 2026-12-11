// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#ifndef AFD_NATIVE_COMBINE_RECV_TILING_H
#define AFD_NATIVE_COMBINE_RECV_TILING_H

#include <cstdint>

#include "afd_native_capacity.h"

struct AfdNativeCombineRecvTilingData {
    uint64_t generation;
    int32_t rank;
    int32_t numTokens;
    int32_t expectedF;
    uint32_t usePaSlot;
    int32_t paCommRoundTokens;
};

namespace AfdNativeCombineRecvConfig {
constexpr int32_t kFourRanks = 1;
constexpr int32_t kEightRanks = 2;
constexpr int32_t kExperts = 512;
constexpr int32_t kMaxTokensPerRank = AfdNativeCapacity::kMaxTokensPerRank;
constexpr int32_t kPaCommRoundTokens = AfdNativeCapacity::kPaCommunicationRoundTokens;
constexpr int32_t kPaMaxTokensPerRank = AfdNativeCapacity::kPaMaxMicrobatchTokens;
constexpr int32_t kHidden = AfdNativeCapacity::kHidden;
constexpr int32_t kTopK = AfdNativeCapacity::kTopK;
constexpr int32_t kVecCores = 64;
constexpr int32_t kNativeUbBytes = 221184;
constexpr int64_t kNativeContextBytes = 36872;
constexpr int64_t kReturnControlBytes = 512;
}  // namespace AfdNativeCombineRecvConfig

#endif  // AFD_NATIVE_COMBINE_RECV_TILING_H
