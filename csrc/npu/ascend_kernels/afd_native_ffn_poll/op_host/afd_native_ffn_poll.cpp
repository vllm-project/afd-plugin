// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "../op_kernel/afd_native_ffn_poll_tiling.h"
#include "register/op_def_registry.h"

namespace {
enum Input { kControl };
enum Output { kObservation };

constexpr int64_t kControlBytes = 9216;
constexpr int64_t kVectorWords = 4;
constexpr uint32_t kTilingKey = 0;

bool ReadConfig(const gert::RuntimeAttrs* attrs, AfdNativeFfnPollTilingData& config)
{
    const auto* ranks = attrs == nullptr ? nullptr : attrs->GetInt(0);
    if (ranks == nullptr || (*ranks != 4 && *ranks != 8)) {
        return false;
    }
    config.physicalRanks = static_cast<uint32_t>(*ranks);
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
}  // namespace

namespace optiling {
static ge::graphStatus TilingForAfdNativeFfnPoll(gert::TilingContext* context)
{
    AfdNativeFfnPollTilingData config{};
    if (!ReadConfig(context->GetAttrs(), config) ||
        !IsVector(context->GetInputShape(kControl), kControlBytes) ||
        !IsType(context->GetInputDesc(kControl), ge::DT_UINT8) ||
        !IsVector(context->GetOutputShape(kObservation), kVectorWords) ||
        !IsType(context->GetOutputDesc(kObservation), ge::DT_INT64)) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<AfdNativeFfnPollTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *tiling = config;
    workspace[0] = 0;
    context->SetBlockDim(1);
    context->SetTilingKey(kTilingKey);
    return ge::GRAPH_SUCCESS;
}

struct AfdNativeFfnPollCompileInfo {};
static ge::graphStatus PrepareAfdNativeFfnPoll(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AfdNativeFfnPoll)
    .Tiling(TilingForAfdNativeFfnPoll)
    .TilingParse<AfdNativeFfnPollCompileInfo>(PrepareAfdNativeFfnPoll);
}  // namespace optiling

namespace ge {
static graphStatus InferAfdNativeFfnPollShape(gert::InferShapeContext* context)
{
    AfdNativeFfnPollTilingData config{};
    if (!ReadConfig(context->GetAttrs(), config)) {
        return GRAPH_FAILED;
    }
    auto* shape = context->GetOutputShape(kObservation);
    shape->SetDimNum(1);
    shape->SetDim(0, kVectorWords);
    return GRAPH_SUCCESS;
}

static graphStatus InferAfdNativeFfnPollType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kObservation, DT_INT64);
    return GRAPH_SUCCESS;
}

IMPL_OP(AfdNativeFfnPoll)
    .InferShape(InferAfdNativeFfnPollShape)
    .InferDataType(InferAfdNativeFfnPollType);
}  // namespace ge

namespace ops {
class AfdNativeFfnPoll : public OpDef {
public:
    explicit AfdNativeFfnPoll(const char* name) : OpDef(name)
    {
        this->Input("control").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("observation").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("physical_ranks").Int();
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(AfdNativeFfnPoll);
}  // namespace ops
