// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "aclnn_afd_ffn_scheduler_v2.h"
#include "aclnnInner_afd_ffn_scheduler_v2.h"

aclnnStatus aclnnAfdFfnSchedulerV2GetWorkspaceSize(
    const aclTensor* control,
    const aclTensor* nativeWorkspace,
    const aclTensor* observation,
    int64_t physicalRanks,
    int64_t rank,
    int64_t expectedSources,
    const aclTensor* pick,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdFfnSchedulerV2GetWorkspaceSize(
        control, nativeWorkspace, observation, physicalRanks, rank, expectedSources, 0, 0, pick, workspaceSize, executor);
}

aclnnStatus aclnnAfdFfnSchedulerV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdFfnSchedulerV2(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnAfdFfnSchedulerDaV2GetWorkspaceSize(const aclTensor* control, const aclTensor* nativeWorkspace,
    const aclTensor* observation, int64_t physicalRanks, int64_t rank, int64_t eligibleSources, int64_t rows,
    const aclTensor* pick, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdFfnSchedulerV2GetWorkspaceSize(
        control, nativeWorkspace, observation, physicalRanks, rank, eligibleSources, rows, 0, pick, workspaceSize, executor);
}

aclnnStatus aclnnAfdFfnSchedulerDaV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdFfnSchedulerV2(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnAfdFfnSchedulerLayeredV2GetWorkspaceSize(const aclTensor* control, const aclTensor* nativeWorkspace,
    const aclTensor* observation, int64_t physicalRanks, int64_t rank, int64_t eligibleSources, int64_t rows,
    int64_t modelLayers, const aclTensor* pick, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAfdFfnSchedulerV2GetWorkspaceSize(control, nativeWorkspace, observation,
        physicalRanks, rank, eligibleSources, rows, modelLayers, pick, workspaceSize, executor);
}

aclnnStatus aclnnAfdFfnSchedulerLayeredV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAfdFfnSchedulerV2(workspace, workspaceSize, executor, stream);
}
