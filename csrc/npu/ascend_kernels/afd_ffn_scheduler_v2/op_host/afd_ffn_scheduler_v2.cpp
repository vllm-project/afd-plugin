// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "../op_kernel/afd_native_ffn_scheduler_tiling.h"
#include "../op_kernel/afd_native_ffn_active.hpp"
#include "../op_kernel/afd_native_capacity.h"
#include "register/op_def_registry.h"

namespace {
enum Input { kControl, kNativeWorkspace, kObservation };
enum Output { kPick };

constexpr int64_t kControlBytes = AfdNativeCapacity::kControlPlaneBytes;
constexpr int64_t kVectorWords = 4;
constexpr uint32_t kTilingKey = 0;

bool ReadConfig(const gert::RuntimeAttrs* attrs, AfdNativeFfnSchedulerTilingData& config)
{
    if (attrs == nullptr) {
        return false;
    }
    const auto* ranks = attrs->GetInt(0);
    const auto* rank = attrs->GetInt(1);
    const auto* sources = attrs->GetInt(2);
    const auto* daRows = attrs->GetInt(3);
    const auto* layers = attrs->GetInt(4);
    if (ranks == nullptr || rank == nullptr || sources == nullptr ||
        (*ranks != 4 && *ranks != 8) || *rank < *ranks / 2 || *rank >= *ranks ||
        *sources <= 0 || (static_cast<uint64_t>(*sources) >> ((daRows != nullptr && *daRows > 0) ? deep_ep::afd::kAfdPaWindowLimit * *ranks / 2 : *ranks / 2)) != 0) {
        return false;
    }
    constexpr int64_t kAlignment = 32;
    const auto maxRows = *ranks / 2 * AfdNativeCapacity::kMaxTokensPerRank * AfdNativeCapacity::kTopK +
        AfdNativeCapacity::kFlash.LocalExperts(*ranks) * (kAlignment - 1);
    const auto maxAligned = (maxRows + kAlignment - 1) / kAlignment * kAlignment;
    if ((daRows != nullptr && (*daRows < 0 || *daRows > maxAligned || *daRows % kAlignment != 0)) ||
        (layers != nullptr && (*layers < 0 || *layers > INT32_MAX))) {
        return false;
    }
    config.physicalRanks = static_cast<uint32_t>(*ranks);
    config.expectedSources = static_cast<uint32_t>(*sources);
    config.daRowsCapacity = daRows == nullptr ? 0 : static_cast<uint32_t>(*daRows);
    config.modelLayerCount = layers == nullptr ? 0 : static_cast<uint32_t>(*layers);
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
static ge::graphStatus TilingForAfdFfnSchedulerV2(gert::TilingContext* context)
{
    AfdNativeFfnSchedulerTilingData config{};
    if (!ReadConfig(context->GetAttrs(), config) ||
        !IsVector(context->GetInputShape(kControl), kControlBytes) ||
        !IsType(context->GetInputDesc(kControl), ge::DT_UINT8) ||
        !IsVector(context->GetInputShape(kNativeWorkspace), deep_ep::afd::kAfdFfnWorkspaceBytes) ||
        !IsType(context->GetInputDesc(kNativeWorkspace), ge::DT_UINT8) ||
        !IsVector(context->GetInputShape(kObservation), kVectorWords) ||
        !IsType(context->GetInputDesc(kObservation), ge::DT_INT64) ||
        !IsVector(context->GetOutputShape(kPick), kVectorWords + (config.modelLayerCount != 0)) ||
        !IsType(context->GetOutputDesc(kPick), ge::DT_INT64)) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<AfdNativeFfnSchedulerTilingData>();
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

struct AfdNativeFfnSchedulerCompileInfo {};
static ge::graphStatus PrepareAfdFfnSchedulerV2(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AfdFfnSchedulerV2)
    .Tiling(TilingForAfdFfnSchedulerV2)
    .TilingParse<AfdNativeFfnSchedulerCompileInfo>(PrepareAfdFfnSchedulerV2);
}  // namespace optiling

namespace ge {
static graphStatus InferAfdFfnSchedulerV2Shape(gert::InferShapeContext* context)
{
    AfdNativeFfnSchedulerTilingData config{};
    if (!ReadConfig(context->GetAttrs(), config)) {
        return GRAPH_FAILED;
    }
    auto* shape = context->GetOutputShape(kPick);
    shape->SetDimNum(1);
    shape->SetDim(0, kVectorWords + (config.modelLayerCount != 0));
    return GRAPH_SUCCESS;
}

static graphStatus InferAfdFfnSchedulerV2Type(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kPick, DT_INT64);
    return GRAPH_SUCCESS;
}

IMPL_OP(AfdFfnSchedulerV2)
    .InferShape(InferAfdFfnSchedulerV2Shape)
    .InferDataType(InferAfdFfnSchedulerV2Type);
}  // namespace ge

namespace ops {
class AfdFfnSchedulerV2 : public OpDef {
public:
    explicit AfdFfnSchedulerV2(const char* name) : OpDef(name)
    {
        this->Input("control").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("native_workspace").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("observation").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("pick").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("physical_ranks").Int();
        this->Attr("rank").Int();
        this->Attr("expected_sources").Int();
        this->Attr("da_rows").AttrType(OPTIONAL).Int(0);
        this->Attr("model_layer_count").AttrType(OPTIONAL).Int(0);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(AfdFfnSchedulerV2);
}  // namespace ops
