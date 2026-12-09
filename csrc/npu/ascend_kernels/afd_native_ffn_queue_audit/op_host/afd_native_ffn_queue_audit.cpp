// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "../op_kernel/afd_native_ffn_queue_audit_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingForAfdNativeFfnQueueAudit(gert::TilingContext* context)
{
    using namespace AfdNativeFfnQueueAuditConfig;
    const auto* input = context->GetInputShape(0);
    const auto* input_desc = context->GetInputDesc(0);
    const auto* output = context->GetOutputShape(0);
    const auto* output_desc = context->GetOutputDesc(0);
    if (input == nullptr || input_desc == nullptr || output == nullptr || output_desc == nullptr ||
        input->GetStorageShape().GetDimNum() != 1 || input->GetStorageShape().GetDim(0) != kContextBytes ||
        input_desc->GetDataType() != ge::DT_UINT8 ||
        output->GetStorageShape().GetDimNum() != 2 ||
        output->GetStorageShape().GetDim(0) != kLanes || output->GetStorageShape().GetDim(1) != kReportWords ||
        output_desc->GetDataType() != ge::DT_INT64) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<AfdNativeFfnQueueAuditTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *tiling = {};
    workspace[0] = 0;
    context->SetBlockDim(kLanes);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

struct AfdNativeFfnQueueAuditCompileInfo {};
static ge::graphStatus PrepareAfdNativeFfnQueueAudit(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AfdNativeFfnQueueAudit)
    .Tiling(TilingForAfdNativeFfnQueueAudit)
    .TilingParse<AfdNativeFfnQueueAuditCompileInfo>(PrepareAfdNativeFfnQueueAudit);
}  // namespace optiling

namespace ge {
static graphStatus InferAfdNativeFfnQueueAuditShape(gert::InferShapeContext* context)
{
    using namespace AfdNativeFfnQueueAuditConfig;
    auto* shape = context->GetOutputShape(0);
    shape->SetDimNum(2);
    shape->SetDim(0, kLanes);
    shape->SetDim(1, kReportWords);
    return GRAPH_SUCCESS;
}

static graphStatus InferAfdNativeFfnQueueAuditType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, DT_INT64);
    return GRAPH_SUCCESS;
}

IMPL_OP(AfdNativeFfnQueueAudit)
    .InferShape(InferAfdNativeFfnQueueAuditShape)
    .InferDataType(InferAfdNativeFfnQueueAuditType);
}  // namespace ge

namespace ops {
class AfdNativeFfnQueueAudit : public OpDef {
public:
    explicit AfdNativeFfnQueueAudit(const char* name) : OpDef(name)
    {
        this->Input("device_context").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("report").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(AfdNativeFfnQueueAudit);
}  // namespace ops
