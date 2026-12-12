// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "aclnn/acl_meta.h"

extern "C" {

__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncDispatchRecvV2GetWorkspaceSize(
    const aclTensor* recvBuffer, const aclTensor* nativeWorkspace,
    const aclTensor* rankPrefix, const aclTensor* expertPrefix,
    const aclTensor* deviceContext, const aclTensor* control, const aclTensor* groupList,
    int64_t physicalRanks, int64_t rank, int64_t rows, int64_t fp8, int64_t expectedSources, int64_t generation,
    const aclTensor* recvX, const aclTensor* recvSf, const aclTensor* recvTopkWeights,
    const aclTensor* recvSrcMetadata, uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdAsyncDispatchRecvV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

}  // extern "C"
