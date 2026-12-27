// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "aclnn/acl_meta.h"

extern "C" {

__attribute__((visibility("default")))
uint64_t afdCamV2GraphReplayAbiId();

__attribute__((visibility("default")))
aclnnStatus aclnnAfdCamV2DispatchSendGraphGetWorkspaceSize(
    const aclTensor* x, const aclTensor* sf, const aclTensor* topkIdx, const aclTensor* topkWeights,
    const aclTensor* recvBuffer, const aclTensor* nativeWorkspace, const aclTensor* deviceContext, const aclTensor* control,
    const aclTensor* issueDomain, const aclTensor* txnCell, const aclTensor* validTokens,
    int64_t physicalRanks, int64_t rank, int64_t capacityTokens, int64_t sfTokenStride, int64_t sfHiddenStride,
    int64_t usePaSlot, int64_t modelLayer, int64_t paCommRoundTokens,
    const aclTensor* metadataSendBuffer, const aclTensor* dstBufferSlotIdx, const aclTensor* dstGsgeIdx,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdCamV2DispatchSendGraph(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

}  // extern "C"
