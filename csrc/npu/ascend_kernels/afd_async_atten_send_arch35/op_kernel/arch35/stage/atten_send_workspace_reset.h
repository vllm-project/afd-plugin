/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Implement the workspace reset stage of the AFD Mega pipeline.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef MEGA_DISPATCH_SEND_WORKSPACE_RESET_H
#define MEGA_DISPATCH_SEND_WORKSPACE_RESET_H

#include "../common/atten_send_utils.h"

namespace MegaDispatchSendImpl {

using namespace AscendC;

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
// Clear contiguous flag workspace; prefetch additionally clears its separate GMM1 tile-status area.
// Clear ranges use element counts recorded by WorkspaceInfo at allocation, keeping them tied to the layout.
template <bool TopkWeightsPrefetch>
__aicore__ inline void ResetSyncStatus(const AivJobContext &job, const Params &params, int32_t resetBatchElementCount,
                                       LocalTensor<int32_t> &resetTensor)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (job.totalJobs == 0U || job.jobIndex >= job.totalJobs || resetBatchElementCount <= 0) {
        return;
    }
    SyncFuncStatic<AscendC::HardEvent::V_MTE3, SYNC_EVENT_ID2>();
    ResetWorkspaceRegion<1>(job, params.workspaceInfo.flagActivationToGmm2Ptr,
                            static_cast<int32_t>(params.workspaceInfo.flagResetElementCount), resetBatchElementCount,
                            resetTensor);
    if constexpr (TopkWeightsPrefetch) {
        ResetWorkspaceRegion<1>(job, params.workspaceInfo.gmm1TileStatusPtr,
                                static_cast<int32_t>(params.workspaceInfo.gmm1TileStatusElementCount),
                                resetBatchElementCount, resetTensor);
    }
}
#endif

} // namespace MegaDispatchSendImpl

#endif // MEGA_DISPATCH_SEND_WORKSPACE_RESET_H
