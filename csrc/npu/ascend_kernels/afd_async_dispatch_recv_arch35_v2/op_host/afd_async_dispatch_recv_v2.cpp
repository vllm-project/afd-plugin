// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "../op_kernel/cam_v2_role_layout.h"
#include "../op_kernel/afd_native_dispatch_recv_tiling.h"
#include "../op_kernel/afd_native_ffn_active.hpp"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
using namespace AfdNativeDispatchRecvConfig;

enum Attr { kPhysicalRanksAttr, kRankAttr, kRowsAttr, kFp8Attr, kExpectedSourcesAttr, kGenerationAttr };
enum Input { kRecvBuffer, kNativeWorkspace, kRankPrefix, kExpertPrefix, kDeviceContext, kControl, kGroupList };
enum Output { kRecvX, kRecvSf, kRecvTopKWeights, kRecvSrcMetadata };

// Pinned Native f5ea304 layout::EPSignals, including the aligned LB region.
constexpr int64_t kNativeWorkspaceBytes = 10 * 1024 * 1024;

struct ShapeConfig {
    int64_t ranks;
    int64_t rank;
    int64_t rows;
    bool fp8;
    int32_t expectedSources;
    uint64_t generation;

    int64_t MaxRecvTokens() const { return AfdNativeCapacity::SourceSlots(ranks) * kMaxTokensPerRank; }
    int64_t LocalExperts() const { return model.LocalExperts(ranks); }
    ge::DataType OutputType() const { return fp8 ? ge::DT_FLOAT8_E4M3FN : ge::DT_BF16; }
    bool Bounded() const { return expectedSources == deep_ep::afd::kAfdUseFrozenPiece ||
        expectedSources == deep_ep::afd::kAfdUseFrozenDa || expectedSources == deep_ep::afd::kAfdPlanFrozenPa; }
    bool Live() const { return generation != 0 || expectedSources == deep_ep::afd::kAfdUseFrozenSources || Bounded(); }
    AfdNativeCapacity::Geometry model;
};

bool ReadConfig(const gert::RuntimeAttrs* attrs, ShapeConfig& config, const gert::Shape* operand)
{
    if (attrs == nullptr) {
        return false;
    }
    const auto* ranks = attrs->GetInt(kPhysicalRanksAttr);
    const auto* rank = attrs->GetInt(kRankAttr);
    const auto* rows = attrs->GetInt(kRowsAttr);
    const auto* fp8 = attrs->GetInt(kFp8Attr);
    const auto* expectedSources = attrs->GetInt(kExpectedSourcesAttr);
    const auto* generation = attrs->GetInt(kGenerationAttr);
    if (ranks == nullptr || rank == nullptr || rows == nullptr || fp8 == nullptr ||
        expectedSources == nullptr || generation == nullptr ||
        !AfdNativeCapacity::ValidWorld(*ranks) || *rank < AfdNativeCapacity::SourceSlots(*ranks) || *rank >= AfdNativeCapacity::RankSpan(*ranks) || (*fp8 != 0 && *fp8 != 1)) {
        return false;
    }
    const int64_t sourceMask = (int64_t{1} << (AfdNativeCapacity::SourceSlots(*ranks))) - 1;
    const bool scheduled = *expectedSources == deep_ep::afd::kAfdUseFrozenSources ||
        *expectedSources == deep_ep::afd::kAfdUseFrozenPiece || *expectedSources == deep_ep::afd::kAfdUseFrozenDa ||
        *expectedSources == deep_ep::afd::kAfdPlanFrozenPa;
    if (scheduled ? *generation != 0 :
        (*expectedSources < 0 || *expectedSources > sourceMask || (*generation == 0 && *expectedSources != 0))) {
        return false;
    }
    // GE attributes are signed. Preserve the full wire generation bit pattern.
    config = {*ranks, *rank, *rows, *fp8 == 1, static_cast<int32_t>(*expectedSources),
        static_cast<uint64_t>(*generation), AfdNativeCapacity::kFlash};
    // Type inference has no tensor shapes. Tiling and shape inference
    // require the exact local expert extent and validate the matching inbox.
    if (operand == nullptr) return true;
    if (operand->GetDimNum() != 1) return false;
    config.model = AfdNativeCapacity::PrefixGeometry(operand->GetDim(0), config.ranks);
    if (operand->GetDim(0) != config.LocalExperts()) return false;
    const int64_t maxExpanded = config.MaxRecvTokens() * config.model.topK + config.LocalExperts() * (kExpertAlignment - 1);
    if (config.Bounded()) {
        const auto maxAligned = (maxExpanded + kExpertAlignment - 1) / kExpertAlignment * kExpertAlignment;
        return config.rows > 0 && config.rows <= maxAligned && config.rows % kExpertAlignment == 0;
    }
    return config.rows >= maxExpanded;
}

bool IsVectorWithCapacity(const gert::StorageShape* shape, int64_t capacity)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 &&
        shape->GetStorageShape().GetDim(0) >= capacity;
}

bool IsReceiveBuffer(const gert::StorageShape* shape, const ShapeConfig& config)
{
    if (shape == nullptr || shape->GetStorageShape().GetDimNum() != 1) {
        return false;
    }
    const auto bytes = shape->GetStorageShape().GetDim(0);
    if (config.expectedSources == deep_ep::afd::kAfdPlanFrozenPa) {
        return bytes == AfdNativeCapacity::PaDevicePayloadBytes(config.ranks, config.rank, config.fp8, config.model) ||
            deep_ep::afd::IsRolePayloadBytes(bytes, config.ranks, false, true, config.fp8, config.model);
    }
    return bytes == AfdNativeCapacity::RegisteredPayloadBytes(config.ranks, config.fp8, config.model) ||
        (config.expectedSources == deep_ep::afd::kAfdUseFrozenDa &&
         deep_ep::afd::IsRolePayloadBytes(bytes, config.ranks, false, false, config.fp8, config.model)) ||
        ((config.expectedSources == deep_ep::afd::kAfdUseFrozenPiece ||
          config.expectedSources == deep_ep::afd::kAfdUseFrozenSources) &&
         bytes == AfdNativeCapacity::PaDevicePayloadBytes(config.ranks, config.rank, config.fp8, config.model)) ||
        (!config.Live() && bytes == AfdNativeCapacity::DispatchBufferBytes(config.ranks, config.fp8, config.model));
}

bool IsMatrixWithCapacity(const gert::StorageShape* shape, int64_t rows, int64_t cols)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 2 &&
        shape->GetStorageShape().GetDim(0) >= rows && shape->GetStorageShape().GetDim(1) == cols;
}

void SetMatrix(gert::Shape* shape, int64_t rows, int64_t cols)
{
    shape->SetDimNum(2);
    shape->SetDim(0, rows);
    shape->SetDim(1, cols);
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingForAfdNativeDispatchRecv(gert::TilingContext* context)
{
    ShapeConfig config{};
    const auto* modelInput = context->GetInputShape(kExpertPrefix);
    if (!modelInput || !ReadConfig(context->GetAttrs(), config, &modelInput->GetStorageShape()) ||
        !IsReceiveBuffer(context->GetInputShape(kRecvBuffer), config) ||
        !IsVectorWithCapacity(context->GetInputShape(kNativeWorkspace), kNativeWorkspaceBytes) ||
        !IsVectorWithCapacity(context->GetInputShape(kRankPrefix), AfdNativeCapacity::PrefixSlots(config.ranks)) ||
        !IsVectorWithCapacity(context->GetInputShape(kExpertPrefix), config.LocalExperts()) ||
        !IsVectorWithCapacity(context->GetInputShape(kDeviceContext),
            config.Live() ? kNativeContextBytes : 1) ||
        !IsVectorWithCapacity(context->GetInputShape(kControl),
            config.Live() ? kDispatchControlBytes : 1) ||
        !IsMatrixWithCapacity(context->GetOutputShape(kRecvX), config.rows, config.model.hidden) ||
        !IsMatrixWithCapacity(context->GetOutputShape(kRecvSf),
            config.fp8 ? config.rows : 1, config.fp8 ? config.model.scalePairs : 1) ||
        !IsVectorWithCapacity(context->GetOutputShape(kRecvTopKWeights), config.rows) ||
        !IsMatrixWithCapacity(context->GetOutputShape(kRecvSrcMetadata), config.MaxRecvTokens(), (config.model.topK + 2))) {
        return ge::GRAPH_FAILED;
    }
    const auto* output = context->GetOutputDesc(kRecvX);
    if (output == nullptr || output->GetDataType() != config.OutputType()) {
        return ge::GRAPH_FAILED;
    }
    const auto* groupList = context->GetOptionalInputShape(kGroupList);
    if (groupList == nullptr && config.expectedSources == deep_ep::afd::kAfdPlanFrozenPa) {
        return ge::GRAPH_FAILED;
    }
    if (groupList != nullptr) {
        const auto* desc = context->GetOptionalInputDesc(kGroupList);
        if ((config.expectedSources != deep_ep::afd::kAfdUseFrozenPiece &&
             config.expectedSources != deep_ep::afd::kAfdUseFrozenDa &&
             config.expectedSources != deep_ep::afd::kAfdPlanFrozenPa) || desc == nullptr ||
            desc->GetDataType() != ge::DT_INT64 ||
            groupList->GetStorageShape().GetDimNum() != 1 ||
            groupList->GetStorageShape().GetDim(0) != config.LocalExperts()) {
            return ge::GRAPH_FAILED;
        }
    }
    auto* tiling = context->GetTilingData<AfdNativeDispatchRecvTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // Native DR uses a fixed UB layout and joins the AIVs within this rank.
    constexpr uint32_t kBatchSchedule = 1;
    if (context->SetLocalMemorySize(kNativeUbBytes) != ge::GRAPH_SUCCESS ||
        context->SetScheduleMode(kBatchSchedule) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tiling->rank = static_cast<int32_t>(config.rank);
    tiling->expectedSources = config.expectedSources;
    tiling->generation = config.generation;
    tiling->rows = config.Bounded() ? static_cast<uint32_t>(config.rows) : 0;
    tiling->withGroupList = groupList != nullptr;
    workspace[0] = 0;
    const int cores = AfdNativeCapacity::TransportCores(config.ranks,
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCoreNumAiv());
    if (!cores) return ge::GRAPH_FAILED;
    context->SetBlockDim(cores);
    const auto wire = AfdNativeCapacity::WireKey(config.ranks, config.model.index);
    if (!wire) return ge::GRAPH_FAILED;
    context->SetTilingKey(2 * wire - 1 + static_cast<uint32_t>(config.fp8));
    return ge::GRAPH_SUCCESS;
}

struct AfdNativeDispatchRecvCompileInfo {};
static ge::graphStatus PrepareAfdNativeDispatchRecv(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AfdAsyncDispatchRecvV2)
    .Tiling(TilingForAfdNativeDispatchRecv)
    .TilingParse<AfdNativeDispatchRecvCompileInfo>(PrepareAfdNativeDispatchRecv);
}  // namespace optiling

namespace ge {
static graphStatus InferAfdNativeDispatchRecvShape(gert::InferShapeContext* context)
{
    ShapeConfig config{};
    const auto* modelInput = context->GetInputShape(kExpertPrefix);
    if (!modelInput || !ReadConfig(context->GetAttrs(), config, modelInput)) {
        return GRAPH_FAILED;
    }
    SetMatrix(context->GetOutputShape(kRecvX), config.rows, config.model.hidden);
    SetMatrix(context->GetOutputShape(kRecvSf), config.fp8 ? config.rows : 1, config.fp8 ? config.model.scalePairs : 1);
    auto* weightShape = context->GetOutputShape(kRecvTopKWeights);
    weightShape->SetDimNum(1);
    weightShape->SetDim(0, config.rows);
    SetMatrix(context->GetOutputShape(kRecvSrcMetadata), config.MaxRecvTokens(), (config.model.topK + 2));
    return GRAPH_SUCCESS;
}

static graphStatus InferAfdNativeDispatchRecvType(gert::InferDataTypeContext* context)
{
    ShapeConfig config{};
    if (!ReadConfig(context->GetAttrs(), config, nullptr)) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(kRecvX, config.OutputType());
    context->SetOutputDataType(kRecvSf, DT_INT16);
    context->SetOutputDataType(kRecvTopKWeights, DT_FLOAT);
    context->SetOutputDataType(kRecvSrcMetadata, DT_INT32);
    return GRAPH_SUCCESS;
}

IMPL_OP(AfdAsyncDispatchRecvV2)
    .InferShape(InferAfdNativeDispatchRecvShape)
    .InferDataType(InferAfdNativeDispatchRecvType);
}  // namespace ge

namespace ops {
class AfdAsyncDispatchRecvV2 : public OpDef {
public:
    explicit AfdAsyncDispatchRecvV2(const char* name) : OpDef(name)
    {
        this->Input("recv_buffer").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("native_workspace").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("rank_prefix").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("expert_prefix").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("device_context").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("control").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("group_list").ParamType(OPTIONAL).DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("recv_x").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_FLOAT8_E4M3FN})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("recv_sf").ParamType(REQUIRED).DataType({ge::DT_INT16, ge::DT_INT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("recv_topk_weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("recv_src_metadata").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Attr("physical_ranks").Int();
        this->Attr("rank").Int();
        this->Attr("rows").Int();
        this->Attr("fp8").Int();
        this->Attr("expected_sources").Int();
        this->Attr("generation").Int();
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(AfdAsyncDispatchRecvV2);
}  // namespace ops
