// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the AFD plugin project

#include "aclnn_layered_mx.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"

using namespace op;
OP_TYPE_REGISTER(GroupedMatmulLayeredMx);

aclnnStatus aclnnAfdMxGmmGetWorkspaceSize(
    const aclTensorList *x, const aclTensorList *weight, const aclTensorList *bias,
    const aclTensorList *weightScale, const aclTensor *xScale, const aclTensor *layerIndex,
    const aclTensor *groupList, int64_t splitItem, int64_t groupListType, bool transposeWeight,
    const aclTensorList *y, uint64_t *workspaceSize, aclOpExecutor **outExecutor)
{
    auto holder = CREATE_EXECUTOR();
    auto *executor = holder.get();
    if (executor == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    if (x == nullptr || x->Size() != 1 || weight == nullptr || weight->Size() == 0 ||
        weightScale == nullptr || weightScale->Size() != weight->Size() ||
        (bias != nullptr && bias->Size() != 0 && bias->Size() != weight->Size()) ||
        xScale == nullptr || layerIndex == nullptr || groupList == nullptr ||
        y == nullptr || y->Size() != 1 || workspaceSize == nullptr || outExecutor == nullptr) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((*y)[0]->IsEmpty()) {
        *workspaceSize = 0;
        holder.ReleaseTo(outExecutor);
        return ACLNN_SUCCESS;
    }
    const bool mixed = (*x)[0]->GetDataType() == DataType::DT_FLOAT8_E4M3FN &&
                       (*weight)[0]->GetDataType() == DataType::DT_FLOAT4_E2M1;
    const auto *firstWeight = (*weight)[0];
    const auto *firstScale = (*weightScale)[0];
    const auto *weightMeta = executor->AllocTensorList(&firstWeight, 1);
    const auto *scaleMeta = executor->AllocTensorList(&firstScale, 1);
    const bool hasBias = bias && bias->Size() != 0;
    // The binary key includes the dtypes of these dynamic inputs. Zero-sized
    // descriptors select the compiled signature while tiling keeps them absent.
    const auto *emptyFloat = executor->AllocTensor({0}, DataType::DT_FLOAT);
    const auto *emptyScale = executor->AllocTensor({0}, DataType::DT_FLOAT8_E8M0);
    const auto *firstBias = hasBias ? (*bias)[0] :
        (mixed ? executor->AllocTensor({0}, DataType::DT_BF16) : emptyFloat);
    if (emptyFloat == nullptr || emptyScale == nullptr || firstBias == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    const auto *biasMeta = executor->AllocTensorList(&firstBias, 1);
    const auto *emptyFloatList = executor->AllocTensorList(&emptyFloat, 1);
    const auto *emptyScaleList = executor->AllocTensorList(&emptyScale, 1);
    if (weightMeta == nullptr || scaleMeta == nullptr || biasMeta == nullptr ||
        emptyFloatList == nullptr || emptyScaleList == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    [[maybe_unused]] static const bool registered = [] {
        BinConfigJsonDict::UpdateConfigJsonPath(GroupedMatmulLayeredMxOpTypeId(), "grouped_matmul_layered_mx.json");
        return true;
    }();
    // Keep CANN's single-layer tiling inputs and give the device the full lists.
    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        GroupedMatmulLayeredMx,
        OP_INPUT(x, weightMeta, biasMeta, mixed ? emptyScaleList : scaleMeta, emptyFloatList,
                 mixed ? scaleMeta : emptyScaleList, emptyFloatList, groupList, xScale, layerIndex, weight, weightScale,
                 hasBias ? bias : emptyFloatList),
        OP_OUTPUT(y),
        OP_ATTR(splitItem, int64_t{-1}, transposeWeight, false, int64_t{0}, groupListType,
                int64_t{0}, static_cast<const aclIntArray *>(nullptr)));
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    *workspaceSize = executor->GetWorkspaceSize();
    holder.ReleaseTo(outExecutor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAfdMxGmm(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
