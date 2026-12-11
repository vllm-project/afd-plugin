// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#ifndef AFD_NATIVE_COMBINE_SEND_TILING_H
#define AFD_NATIVE_COMBINE_SEND_TILING_H

#include <cstdint>

#include "afd_native_capacity.h"

struct AfdNativeCombineSendTilingData {
    uint64_t generation;
    int32_t rank;
    int32_t expectedSources;
    uint32_t rows;
    uint32_t paDeviceRound;
};

namespace AfdNativeCombineSendConfig {
constexpr int32_t kFourRanks = 1;
constexpr int32_t kEightRanks = 2;
constexpr int32_t kExperts = 512;
constexpr int32_t kMaxTokensPerRank = AfdNativeCapacity::kMaxTokensPerRank;
constexpr int32_t kExpertAlignment = 32;
constexpr int32_t kHidden = AfdNativeCapacity::kHidden;
constexpr int32_t kTopK = AfdNativeCapacity::kTopK;
constexpr int32_t kVecCores = 64;
constexpr int32_t kNativeUbBytes = 221184;
constexpr int64_t kNativeWorkspaceBytes = 10 * 1024 * 1024;
constexpr int64_t kNativeContextBytes = 36872;
constexpr int64_t kReturnControlBytes = 512;
constexpr int64_t kReturnRecordBytes = AfdNativeCapacity::kReturnRecordBytes;
}  // namespace AfdNativeCombineSendConfig

#endif  // AFD_NATIVE_COMBINE_SEND_TILING_H
