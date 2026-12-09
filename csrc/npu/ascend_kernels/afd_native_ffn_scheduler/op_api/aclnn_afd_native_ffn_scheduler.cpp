// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_native_ffn_scheduler.h"
#include "aclnnInner_afd_native_ffn_scheduler.h"

aclnnStatus aclnnAfdNativeFfnSchedulerGetWorkspaceSize(
    const aclTensor* control,
    const aclTensor* nativeWorkspace,
    const aclTensor* observation,
    int64_t physicalRanks,
    int64_t rank,
    int64_t expectedSources,
    const aclTensor* pick,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdNativeFfnSchedulerGetWorkspaceSize(
        control, nativeWorkspace, observation, physicalRanks, rank, expectedSources, 0, 0, pick, workspaceSize, executor);
}

aclnnStatus aclnnAfdNativeFfnScheduler(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdNativeFfnScheduler(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnAfdNativeFfnSchedulerDaGetWorkspaceSize(const aclTensor* control, const aclTensor* nativeWorkspace,
    const aclTensor* observation, int64_t physicalRanks, int64_t rank, int64_t eligibleSources, int64_t rows,
    const aclTensor* pick, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdNativeFfnSchedulerGetWorkspaceSize(
        control, nativeWorkspace, observation, physicalRanks, rank, eligibleSources, rows, 0, pick, workspaceSize, executor);
}

aclnnStatus aclnnAfdNativeFfnSchedulerDa(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdNativeFfnScheduler(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnAfdNativeFfnSchedulerLayeredGetWorkspaceSize(const aclTensor* control, const aclTensor* nativeWorkspace,
    const aclTensor* observation, int64_t physicalRanks, int64_t rank, int64_t eligibleSources, int64_t rows,
    int64_t modelLayers, const aclTensor* pick, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdNativeFfnSchedulerGetWorkspaceSize(control, nativeWorkspace, observation,
        physicalRanks, rank, eligibleSources, rows, modelLayers, pick, workspaceSize, executor);
}

aclnnStatus aclnnAfdNativeFfnSchedulerLayered(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdNativeFfnScheduler(workspace, workspaceSize, executor, stream);
}
