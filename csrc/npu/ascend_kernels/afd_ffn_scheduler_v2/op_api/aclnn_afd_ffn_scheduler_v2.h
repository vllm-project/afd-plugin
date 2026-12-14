// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "aclnn/acl_meta.h"

extern "C" {

__attribute__((visibility("default")))
aclnnStatus aclnnAfdFfnSchedulerV2GetWorkspaceSize(
    const aclTensor* control,
    const aclTensor* nativeWorkspace,
    const aclTensor* observation,
    int64_t physicalRanks,
    int64_t rank,
    int64_t expectedSources,
    const aclTensor* pick,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdFfnSchedulerV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdFfnSchedulerDaV2GetWorkspaceSize(const aclTensor* control, const aclTensor* nativeWorkspace,
    const aclTensor* observation, int64_t physicalRanks, int64_t rank, int64_t eligibleSources, int64_t rows,
    const aclTensor* pick, uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdFfnSchedulerDaV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdFfnSchedulerLayeredV2GetWorkspaceSize(const aclTensor* control, const aclTensor* nativeWorkspace,
    const aclTensor* observation, int64_t physicalRanks, int64_t rank, int64_t eligibleSources, int64_t rows,
    int64_t modelLayers, const aclTensor* pick, uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdFfnSchedulerLayeredV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

}  // extern "C"
