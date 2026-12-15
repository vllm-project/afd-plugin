// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "../op_kernel/cam_v2_mq_poll_abi.h"
#include "../op_kernel/afd_native_dispatch_protocol.hpp"
#include "../op_kernel/afd_native_ffn_active.hpp"
#include "register/op_def_registry.h"

namespace {
using namespace cam_v2;
bool ReadConfig(const gert::RuntimeAttrs* attrs, PollArgs& config)
{
    if (!attrs) return false;
    const auto* physical_ranks = attrs->GetInt(0);
    const auto* pa_mask = attrs->GetInt(1);
    const auto* da_mask = attrs->GetInt(2);
    const auto* model_layers = attrs->GetInt(3);
    if (!physical_ranks || !AfdNativeCapacity::ValidWorld(*physical_ranks) ||
        !pa_mask || !da_mask || !model_layers || *model_layers < 1 || *model_layers > AfdNativeCapacity::kMaxLayers)
        return false;
    const auto sources = AfdNativeCapacity::SourceSlots(*physical_ranks);
    if (*pa_mask < 0 || *pa_mask >= (1LL << sources) ||
        *da_mask < 0 || *da_mask >= (1LL << (kDaSlots * sources)) ||
        (!*pa_mask && !*da_mask)) return false;
    config = {static_cast<uint32_t>(*pa_mask),
        static_cast<uint32_t>(*model_layers), static_cast<uint32_t>(*physical_ranks), 0,
        static_cast<uint64_t>(*da_mask)};
    return true;
}

bool IsVector(const gert::StorageShape* shape, int64_t words)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 &&
        shape->GetStorageShape().GetDim(0) == words;
}

bool IsType(const gert::CompileTimeTensorDesc* desc, ge::DataType type)
{
    return desc != nullptr && desc->GetDataType() == type;
}
}

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    PollArgs cfg{};
    if (!ReadConfig(context->GetAttrs(), cfg) ||
        !IsVector(context->GetInputShape(0), sizeof(deep_ep::afd::AfdDispatchControl)) ||
        !IsVector(context->GetInputShape(1), deep_ep::afd::kAfdFfnWorkspaceBytes) ||
        !IsVector(context->GetInputShape(2), sizeof(deep_ep::afd::AfdDispatchControl)) ||
        !IsVector(context->GetInputShape(3), deep_ep::afd::kAfdFfnWorkspaceBytes) ||
        !IsVector(context->GetInputShape(4), kTimestampWords) ||
        !IsType(context->GetInputDesc(0), ge::DT_UINT8) ||
        !IsType(context->GetInputDesc(1), ge::DT_UINT8) ||
        !IsType(context->GetInputDesc(2), ge::DT_UINT8) ||
        !IsType(context->GetInputDesc(3), ge::DT_UINT8) ||
        !IsType(context->GetInputDesc(4), ge::DT_INT64) ||
        !IsVector(context->GetOutputShape(0), PollWords(cfg.ranks)) ||
        false) return ge::GRAPH_FAILED;
    auto* tiling = context->GetTilingData<PollArgs>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!tiling || !workspace) return ge::GRAPH_FAILED;
    *tiling = cfg;
    workspace[0] = 0;
    context->SetBlockDim(1);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
struct CompileInfo {};
static ge::graphStatus Prepare(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(CamAfdFfnPollTimestampV2).Tiling(Tiling).TilingParse<CompileInfo>(Prepare);
}

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* context)
{
    PollArgs cfg{};
    if (!ReadConfig(context->GetAttrs(), cfg)) return GRAPH_FAILED;
    context->GetOutputShape(0)->SetDimNum(1);
    context->GetOutputShape(0)->SetDim(0, PollWords(cfg.ranks));
    return GRAPH_SUCCESS;
}
static graphStatus InferType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT64);
    return GRAPH_SUCCESS;
}
IMPL_OP(CamAfdFfnPollTimestampV2).InferShape(InferShape).InferDataType(InferType);
}

namespace ops {
class CamAfdFfnPollTimestampV2 : public OpDef {
public:
    explicit CamAfdFfnPollTimestampV2(const char* name) : OpDef(name)
    {
        this->Input("pa_control").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("pa_workspace").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("da_control").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("da_workspace").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("timestamps").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("poll").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("physical_ranks").Int();
        this->Attr("pa_mask").Int();
        this->Attr("da_mask").Int();
        this->Attr("model_layers").Int();
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(CamAfdFfnPollTimestampV2);
}
