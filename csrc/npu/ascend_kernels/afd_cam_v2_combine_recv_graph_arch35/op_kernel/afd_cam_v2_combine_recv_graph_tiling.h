// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#ifndef AFD_CAM_V2_COMBINE_RECV_GRAPH_TILING_H
#define AFD_CAM_V2_COMBINE_RECV_GRAPH_TILING_H

#include <cstdint>

#include "afd_native_capacity.h"

// Phase 3 CAM V2 Graph Replay combine-recv tiling. The token count and
// generation are NOT part of the tiling: CR reads the immutable txn-cell
// snapshot (written by DS) at runtime, so a single captured graph can be
// replayed without re-tiling.
struct AfdCamV2CombineRecvGraphTilingData {
    int32_t capacityTokens;
    int32_t rank;
    int32_t expectedF;
    uint32_t retirePaSlot;
    uint32_t paCommRoundTokens;
};

namespace AfdCamV2CombineRecvGraphConfig {
constexpr int32_t kMaxTokensPerRank = AfdNativeCapacity::kMaxTokensPerRank;
constexpr int32_t kPaCommRoundTokens = AfdNativeCapacity::kPaCommunicationRoundTokens;
constexpr int32_t kPaMaxTokensPerRank = AfdNativeCapacity::kPaMaxMicrobatchTokens;
constexpr int32_t kTopK = AfdNativeCapacity::kTopK;
constexpr int32_t kVecCores = AfdNativeCapacity::kVectorCores;
constexpr int32_t kNativeUbBytes = AfdNativeCapacity::kUbBytes;
constexpr int64_t kNativeContextBytes = 36872;
constexpr int64_t kReturnControlBytes = 512;
constexpr int64_t kTxnCellBytes = 128;
}  // namespace AfdCamV2CombineRecvGraphConfig

#endif  // AFD_CAM_V2_COMBINE_RECV_GRAPH_TILING_H
