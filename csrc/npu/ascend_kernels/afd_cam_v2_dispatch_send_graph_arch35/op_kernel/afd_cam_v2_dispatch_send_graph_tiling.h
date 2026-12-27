// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#ifndef AFD_CAM_V2_DISPATCH_SEND_GRAPH_TILING_H
#define AFD_CAM_V2_DISPATCH_SEND_GRAPH_TILING_H

#include <cstdint>

#include "afd_native_capacity.h"

// Phase 3 CAM V2 Graph Replay dispatch-send tiling. The token count is NOT
// part of the tiling: the control-owner AIV reads the live NPU `validTokens`
// int32[1] at runtime, so a single captured graph can be replayed with any
// 0 <= N <= capacityTokens without re-tiling. There is no `generation` field
// either; the issue domain cursor is advanced atomically on device.
struct AfdCamV2DispatchSendGraphTilingData {
    int32_t capacityTokens;
    int32_t rank;
    int32_t sfTokenStride;
    int32_t sfHiddenStride;
    uint32_t usePaSlot;
    uint32_t modelLayer;
    uint32_t paCommRoundTokens;
};

namespace AfdCamV2DispatchSendGraphConfig {
constexpr int32_t kMaxTokensPerRank = AfdNativeCapacity::kMaxTokensPerRank;
constexpr int32_t kExpertAlignment = AfdNativeCapacity::kExpertRowsAlignment;
constexpr int32_t kTopK = AfdNativeCapacity::kTopK;
constexpr int32_t kVecCores = AfdNativeCapacity::kVectorCores;
constexpr int32_t kNativeUbBytes = AfdNativeCapacity::kUbBytes;
constexpr int64_t kNativeWorkspaceBytes = 10 * 1024 * 1024;
constexpr int64_t kNativeContextBytes = 36872;
constexpr int64_t kIssueDomainBytes = 128;
constexpr int64_t kTxnCellBytes = 128;
}  // namespace AfdCamV2DispatchSendGraphConfig

#endif  // AFD_CAM_V2_DISPATCH_SEND_GRAPH_TILING_H
