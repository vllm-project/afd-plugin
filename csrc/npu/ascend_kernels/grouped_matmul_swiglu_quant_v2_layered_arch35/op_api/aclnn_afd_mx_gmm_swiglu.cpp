// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the AFD plugin project

#include "aclnn_layered_mx.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"

using namespace op;
OP_TYPE_REGISTER(GroupedMatmulSwigluQuantV2LayeredMx);

aclnnStatus aclnnAfdMxGmmSwigluGetWorkspaceSize(
    const aclTensor *x, const aclTensorList *weight, const aclTensorList *weightScale,
    const aclTensor *xScale, const aclTensor *groupList, const aclTensor *layerIndex,
    int64_t dequantMode, int64_t quantMode, int64_t groupListType, bool transposeWeight,
    const aclIntArray *tuningConfig, aclTensor *y, aclTensor *yScale,
    uint64_t *workspaceSize, aclOpExecutor **outExecutor)
{
    auto holder = CREATE_EXECUTOR();
    auto *executor = holder.get();
    if (executor == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    if (x == nullptr || weight == nullptr || weight->Size() == 0 ||
        weightScale == nullptr || weightScale->Size() != weight->Size() ||
        xScale == nullptr || layerIndex == nullptr || groupList == nullptr ||
        y == nullptr || yScale == nullptr || workspaceSize == nullptr || outExecutor == nullptr) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (y->IsEmpty()) {
        *workspaceSize = 0;
        holder.ReleaseTo(outExecutor);
        return ACLNN_SUCCESS;
    }
    const auto *firstWeight = (*weight)[0];
    const auto *firstScale = (*weightScale)[0];
    const auto *weightMeta = executor->AllocTensorList(&firstWeight, 1);
    const auto *scaleMeta = executor->AllocTensorList(&firstScale, 1);
    const auto *empty = executor->AllocTensorList(nullptr, 0);
    [[maybe_unused]] static const bool registered = [] {
        BinConfigJsonDict::UpdateConfigJsonPath(GroupedMatmulSwigluQuantV2LayeredMxOpTypeId(),
                                              "grouped_matmul_swiglu_quant_v2_layered_mx.json");
        return true;
    }();
    const auto *none = static_cast<const aclTensor *>(nullptr);
    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        GroupedMatmulSwigluQuantV2LayeredMx,
        OP_INPUT(x, xScale, groupList, weightMeta, scaleMeta, empty, none, none, layerIndex, weight, weightScale),
        OP_OUTPUT(y, yScale),
        OP_ATTR(dequantMode, static_cast<int64_t>(DataType::DT_FLOAT), quantMode, static_cast<int64_t>(y->GetDataType()),
                transposeWeight, groupListType, tuningConfig, int64_t{0}, 0.0f, 1.0f, 0.0f,
                "rint", int64_t{0}, 0.0f));
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    *workspaceSize = executor->GetWorkspaceSize();
    holder.ReleaseTo(outExecutor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAfdMxGmmSwiglu(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
