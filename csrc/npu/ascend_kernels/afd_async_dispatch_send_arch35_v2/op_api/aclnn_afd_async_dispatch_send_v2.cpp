// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_async_dispatch_send_v2.h"
#include "aclnnInner_afd_async_dispatch_send_v2.h"

// The public op signatures did not change. Mark the matching V2 provider so
// a wheel cannot silently send logical expert IDs to a physical-ID kernel.
extern "C" __attribute__((visibility("default"))) void AfdCamV2LogicalExpertsAbi1() {}
extern "C" __attribute__((visibility("default"))) void AfdCamV2RoleTableAbi2() {}
// The mesh context has peer mappings but no CTP queue descriptors.
extern "C" __attribute__((visibility("default"))) void AfdCamV2MeshAbi1() {}

aclnnStatus aclnnAfdAsyncDispatchSendV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* sf, const aclTensor* topkIdx, const aclTensor* topkWeights,
    const aclTensor* recvBuffer, const aclTensor* nativeWorkspace, const aclTensor* deviceContext,
    const aclTensor* control, int64_t physicalRanks, int64_t rank, int64_t numTokens,
    int64_t sfTokenStride, int64_t sfHiddenStride, int64_t generation, int64_t usePaSlot, int64_t modelLayer, int64_t paCommRoundTokens,
    const aclTensor* metadataSendBuffer, const aclTensor* dstBufferSlotIdx, const aclTensor* dstGsgeIdx,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdAsyncDispatchSendV2GetWorkspaceSize(
        x, sf, topkIdx, topkWeights, recvBuffer, nativeWorkspace, deviceContext, control,
        physicalRanks, rank, numTokens, sfTokenStride, sfHiddenStride, generation, usePaSlot, modelLayer, paCommRoundTokens,
        metadataSendBuffer, dstBufferSlotIdx, dstGsgeIdx, workspaceSize, executor);
}

aclnnStatus aclnnAfdAsyncDispatchSendV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdAsyncDispatchSendV2(workspace, workspaceSize, executor, stream);
}
