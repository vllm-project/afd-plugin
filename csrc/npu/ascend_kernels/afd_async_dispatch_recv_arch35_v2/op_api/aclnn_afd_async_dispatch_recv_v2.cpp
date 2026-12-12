// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_async_dispatch_recv_v2.h"
#include "aclnnInner_afd_async_dispatch_recv_v2.h"

aclnnStatus aclnnAfdAsyncDispatchRecvV2GetWorkspaceSize(
    const aclTensor* recvBuffer, const aclTensor* nativeWorkspace,
    const aclTensor* rankPrefix, const aclTensor* expertPrefix,
    const aclTensor* deviceContext, const aclTensor* control, const aclTensor* groupList,
    int64_t physicalRanks, int64_t rank, int64_t rows, int64_t fp8, int64_t expectedSources, int64_t generation,
    const aclTensor* recvX, const aclTensor* recvSf, const aclTensor* recvTopkWeights,
    const aclTensor* recvSrcMetadata, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdAsyncDispatchRecvV2GetWorkspaceSize(
        recvBuffer, nativeWorkspace, rankPrefix, expertPrefix, deviceContext, control, groupList,
        physicalRanks, rank, rows, fp8, expectedSources, generation,
        recvX, recvSf, recvTopkWeights, recvSrcMetadata, workspaceSize, executor);
}

aclnnStatus aclnnAfdAsyncDispatchRecvV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdAsyncDispatchRecvV2(workspace, workspaceSize, executor, stream);
}
