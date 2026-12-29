/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <string.h>
#include "graph/types.h"
#include "aclnn/opdev/platform.h"
#include "aclnnInner_a2e.h"
#include "aclnn_a2e.h"

enum NnopbaseHcclServerType {
    NNOPBASE_HCCL_SERVER_TYPE_AICPU = 0,
    NNOPBASE_HCCL_SERVER_TYPE_MTE,
    NNOPBASE_HCCL_SERVER_TYPE_END
};
extern "C" void __attribute__((weak)) NnopbaseSetHcclServerType(void *executor, NnopbaseHcclServerType sType);

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnA2eGetWorkspaceSize(
    const aclTensor *x, const aclTensor *expertIds, const aclTensor *scales,
    int64_t batchSize, int64_t hiddenSize, int64_t topk,
    int64_t expertRankSize, int64_t attentionRankSize, int64_t rank,
    char *groupEp, int64_t aivNum, int64_t computeGate,
    const aclTensor *expandXOut, const aclTensor *simulateExpertIdsOut,
    const aclTensor *simulateExpertScalesOut, const aclTensor *attenBatchSize,
    const aclTensor *xActiveMaskOut,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    return aclnnInnerA2eGetWorkspaceSize(x, expertIds, scales, nullptr, batchSize,
        hiddenSize, topk, expertRankSize, attentionRankSize, rank, groupEp,
        aivNum, computeGate, 0, expandXOut, simulateExpertIdsOut,
        simulateExpertScalesOut, attenBatchSize, xActiveMaskOut, nullptr,
        workspaceSize, executor);
}

aclnnStatus aclnnA2eMxfp8GetWorkspaceSize(
    const aclTensor *x, const aclTensor *expertIds, const aclTensor *scales,
    const aclTensor *xScale, int64_t batchSize, int64_t hiddenSize, int64_t topk,
    int64_t expertRankSize, int64_t attentionRankSize, int64_t rank,
    char *groupEp, int64_t aivNum, int64_t computeGate, int64_t quantMode,
    const aclTensor *expandXOut, const aclTensor *simulateExpertIdsOut,
    const aclTensor *simulateExpertScalesOut, const aclTensor *attenBatchSize,
    const aclTensor *xActiveMaskOut, const aclTensor *xScaleOut,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    return aclnnInnerA2eGetWorkspaceSize(x, expertIds, scales, xScale, batchSize,
        hiddenSize, topk, expertRankSize, attentionRankSize, rank, groupEp,
        aivNum, computeGate, quantMode, expandXOut, simulateExpertIdsOut,
        simulateExpertScalesOut, attenBatchSize, xActiveMaskOut, xScaleOut,
        workspaceSize, executor);
}

static void SetA2eHcclServerType(aclOpExecutor *executor)
{
    if (NnopbaseSetHcclServerType) {
        if (op::GetCurrentPlatformInfo().GetSocVersion() == op::SocVersion::ASCEND910B) {
            NnopbaseSetHcclServerType(executor, NNOPBASE_HCCL_SERVER_TYPE_AICPU);
        } else {
            NnopbaseSetHcclServerType(executor, NNOPBASE_HCCL_SERVER_TYPE_MTE);
        }
    }
}

aclnnStatus aclnnA2e(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
{
    SetA2eHcclServerType(executor);
    return aclnnInnerA2e(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnA2eMxfp8(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
{
    SetA2eHcclServerType(executor);
    return aclnnInnerA2e(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
