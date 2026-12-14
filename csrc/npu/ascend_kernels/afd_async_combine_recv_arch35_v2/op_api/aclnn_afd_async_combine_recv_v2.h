// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "aclnn/acl_meta.h"

extern "C" {

__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncCombineRecvV2GetWorkspaceSize(
    const aclTensor* topkIdx, const aclTensor* buffer, const aclTensor* deviceContext, const aclTensor* returnControl,
    int64_t physicalRanks, int64_t rank, int64_t numTokens, int64_t expectedF, int64_t generation,
    int64_t retirePaSlot, int64_t paCommRoundTokens, const aclTensor* combinedX, const aclTensor* combinedWeights,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncCombineRecvV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

}  // extern "C"
