/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * Description: AfdAsyncDispatchSend tiling function header file
 * Author: Yan Ming
 * Create: 2025-12-18
 * Note:
 * History:
 * 2025-12-18 create AfdAsyncDispatchSend tiling function header file
 */
#ifndef ASCENDC_AFD_ASYNC_DISPATCH_SEND_TILING_H
#define ASCENDC_AFD_ASYNC_DISPATCH_SEND_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace Cam {
struct AfdAsyncDispatchSendInfo {
    int64_t magic;
    uint32_t maxBatchSize;
    uint32_t batchSize;
    uint32_t hiddenSize;
    uint32_t topk;
    uint32_t moeRankNum;
    uint32_t attnRankNum;
    uint32_t routeExpertNumPerMoe;
    uint32_t attnRankId;
    uint32_t worldSize;
    uint32_t aivNum;
    uint32_t tpSize;
    uint64_t totalUbSize;
    uint64_t totalWorkspaceSize;
    uint32_t cancelEnabled;
    uint32_t layerIndex;
    int dynamicQuant;
};

struct AfdAsyncDispatchSendTilingData {
    Mc2InitTiling mc2InitTiling;
    Mc2CcTiling mc2CcTiling1;
    Mc2CcTiling mc2CcTiling2;
    AfdAsyncDispatchSendInfo moeDistributeDispatchInfo;
};
}  // namespace Cam

#endif
