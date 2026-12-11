// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "aclnn/acl_meta.h"

extern "C" {

__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncCombineSendV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* weights, const aclTensor* recvSrcMetadata, const aclTensor* rankPrefix,
    const aclTensor* buffer, const aclTensor* workspace, const aclTensor* deviceContext, const aclTensor* returnControl,
    int64_t physicalRanks, int64_t rank, int64_t expectedSources, int64_t generation, const aclTensor* sendBuffer,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncCombineSendV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

}  // extern "C"
