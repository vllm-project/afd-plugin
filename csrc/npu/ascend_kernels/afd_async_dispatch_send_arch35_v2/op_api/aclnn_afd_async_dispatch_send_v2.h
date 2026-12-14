// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "aclnn/acl_meta.h"

extern "C" {

__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncDispatchSendV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* sf, const aclTensor* topkIdx, const aclTensor* topkWeights,
    const aclTensor* recvBuffer, const aclTensor* nativeWorkspace, const aclTensor* deviceContext,
    const aclTensor* control, int64_t physicalRanks, int64_t rank, int64_t numTokens,
    int64_t sfTokenStride, int64_t sfHiddenStride, int64_t generation, int64_t usePaSlot, int64_t modelLayer, int64_t paCommRoundTokens,
    const aclTensor* metadataSendBuffer, const aclTensor* dstBufferSlotIdx, const aclTensor* dstGsgeIdx,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncDispatchSendV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

}  // extern "C"
