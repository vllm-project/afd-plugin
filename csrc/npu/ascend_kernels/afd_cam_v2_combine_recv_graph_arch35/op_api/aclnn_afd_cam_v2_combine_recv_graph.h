// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "aclnn/acl_meta.h"

extern "C" {

__attribute__((visibility("default")))
aclnnStatus aclnnAfdCamV2CombineRecvGraphGetWorkspaceSize(
    const aclTensor* topkIdx, const aclTensor* buffer, const aclTensor* deviceContext, const aclTensor* returnControl,
    const aclTensor* txnCell, int64_t physicalRanks, int64_t rank, int64_t capacityTokens, int64_t expectedF,
    int64_t retirePaSlot, int64_t paCommRoundTokens, const aclTensor* combinedX, const aclTensor* combinedWeights,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdCamV2CombineRecvGraph(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

}  // extern "C"
