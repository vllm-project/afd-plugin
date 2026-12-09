// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "aclnn/acl_meta.h"

extern "C" {

__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnSchedulerGetWorkspaceSize(
    const aclTensor* control,
    const aclTensor* nativeWorkspace,
    const aclTensor* observation,
    int64_t physicalRanks,
    int64_t rank,
    int64_t expectedSources,
    const aclTensor* pick,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnScheduler(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnSchedulerDaGetWorkspaceSize(const aclTensor* control, const aclTensor* nativeWorkspace,
    const aclTensor* observation, int64_t physicalRanks, int64_t rank, int64_t eligibleSources, int64_t rows,
    const aclTensor* pick, uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnSchedulerDa(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnSchedulerLayeredGetWorkspaceSize(const aclTensor* control, const aclTensor* nativeWorkspace,
    const aclTensor* observation, int64_t physicalRanks, int64_t rank, int64_t eligibleSources, int64_t rows,
    int64_t modelLayers, const aclTensor* pick, uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default")))
aclnnStatus aclnnAfdNativeFfnSchedulerLayered(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

}  // extern "C"
