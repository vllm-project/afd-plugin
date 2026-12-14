// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_async_combine_send_v2.h"
#include "aclnnInner_afd_async_combine_send_v2.h"

aclnnStatus aclnnAfdAsyncCombineSendV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* weights, const aclTensor* recvSrcMetadata, const aclTensor* rankPrefix,
    const aclTensor* buffer, const aclTensor* workspace, const aclTensor* deviceContext, const aclTensor* returnControl,
    int64_t physicalRanks, int64_t rank, int64_t expectedSources, int64_t generation, const aclTensor* sendBuffer,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdAsyncCombineSendV2GetWorkspaceSize(
        x, weights, recvSrcMetadata, rankPrefix, buffer, workspace, deviceContext, returnControl,
        physicalRanks, rank, expectedSources, generation, sendBuffer, workspaceSize, executor);
}

aclnnStatus aclnnAfdAsyncCombineSendV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdAsyncCombineSendV2(workspace, workspaceSize, executor, stream);
}
