// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "../op_kernel/cam_v2_role_layout.h"
#include "../op_kernel/afd_native_combine_send_tiling.h"
#include "../op_kernel/afd_native_ffn_active.hpp"
#include "../op_kernel/afd_native_pa_device_round.hpp"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
using namespace AfdNativeCombineSendConfig;

enum Attr { kPhysicalRanksAttr, kRankAttr, kExpectedSourcesAttr, kGenerationAttr };
enum Input { kX, kWeights, kRecvSrcMetadata, kRankPrefix, kBuffer, kWorkspace, kDeviceContext, kReturnControl };
enum Output { kSendBuffer };
constexpr uint32_t kBatchSchedule = 1;

struct ShapeConfig {
    int64_t ranks;
    int32_t rank;
    int32_t expectedSources;
    uint64_t generation;

    int64_t MaxRecords() const { return AfdNativeCapacity::SourceSlots(ranks) * kMaxTokensPerRank; }
    int64_t MinExpandedRows() const { return MaxRecords() * model.topK + model.LocalExperts(ranks) * (kExpertAlignment - 1); }
    bool Bounded() const { return expectedSources == deep_ep::afd::kAfdUseFrozenPiece ||
        expectedSources == deep_ep::afd::kAfdUseFrozenDa || expectedSources == deep_ep::afd::kAfdPlanFrozenPa; }
    bool ValidRows(int64_t rows) const
    {
        if (!Bounded()) {
            return rows >= MinExpandedRows();
        }
        const auto maxAligned = (MinExpandedRows() + kExpertAlignment - 1) / kExpertAlignment * kExpertAlignment;
        return rows > 0 && rows <= maxAligned && rows % kExpertAlignment == 0;
    }
    AfdNativeCapacity::Geometry model;
};

bool ReadConfig(const gert::RuntimeAttrs* attrs, ShapeConfig& config, const gert::Shape* operand)
{
    if (attrs == nullptr) {
        return false;
    }
    const auto* ranks = attrs->GetInt(kPhysicalRanksAttr);
    const auto* rank = attrs->GetInt(kRankAttr);
    const auto* expectedSources = attrs->GetInt(kExpectedSourcesAttr);
    const auto* generation = attrs->GetInt(kGenerationAttr);
    if (ranks == nullptr || rank == nullptr || expectedSources == nullptr || generation == nullptr ||
        !AfdNativeCapacity::ValidWorld(*ranks) || *rank < AfdNativeCapacity::SourceSlots(*ranks) || *rank >= AfdNativeCapacity::RankSpan(*ranks)) {
        return false;
    }
    const int64_t allowedSources = (int64_t{1} << (AfdNativeCapacity::SourceSlots(*ranks))) - 1;
    const bool scheduled = *expectedSources == deep_ep::afd::kAfdUseFrozenSources ||
        *expectedSources == deep_ep::afd::kAfdUseFrozenPiece || *expectedSources == deep_ep::afd::kAfdUseFrozenDa ||
        *expectedSources == deep_ep::afd::kAfdPlanFrozenPa;
    if (scheduled ? *generation != 0 :
        (*expectedSources < 0 || *expectedSources > allowedSources || *generation == 0)) {
        return false;
    }
    // Preserve the bit pattern of a uint64 wire generation in GE's signed attribute.
    config = {*ranks, static_cast<int32_t>(*rank), static_cast<int32_t>(*expectedSources),
        static_cast<uint64_t>(*generation), AfdNativeCapacity::kFlash};
    if (!operand || operand->GetDimNum() != 2) return false;
    config.model = AfdNativeCapacity::InputGeometry(operand->GetDim(1));
    if (operand->GetDim(1) != config.model.hidden) return false;
    return true;
}

bool IsVector(const gert::StorageShape* shape, int64_t minSize)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 &&
        shape->GetStorageShape().GetDim(0) >= minSize;
}

bool IsRegisteredBuffer(const gert::StorageShape* shape, int64_t physicalRanks, bool frozenDa,
    const ShapeConfig& config)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 &&
        (AfdNativeCapacity::IsRegisteredPayloadBytes(shape->GetStorageShape().GetDim(0), physicalRanks, config.model) ||
         (frozenDa && deep_ep::afd::IsRoleInboxBytes(shape->GetStorageShape().GetDim(0), physicalRanks, false, config.model)));
}

bool IsPaDeviceReturnControl(const gert::StorageShape* shape)
{
    constexpr auto kPaBytes = static_cast<int64_t>(deep_ep::afd::kAfdPaDeviceReturnControlBytes);
    return IsVector(shape, kPaBytes) && shape->GetStorageShape().GetDim(0) == kPaBytes;
}

bool IsPaDeviceInbox(const gert::StorageShape* shape, int64_t ranks, const ShapeConfig& config)
{
    if (shape == nullptr || shape->GetStorageShape().GetDimNum() != 1) {
        return false;
    }
    const auto bytes = shape->GetStorageShape().GetDim(0);
    return AfdNativeCapacity::IsPaDeviceFInputBytes(bytes, ranks, config.model) ||
        deep_ep::afd::IsRoleInboxBytes(bytes, ranks, true, config.model);
}

bool IsMatrix(const gert::Shape* shape, int64_t minRows, int64_t columns)
{
    return shape != nullptr && shape->GetDimNum() == 2 && shape->GetDim(0) >= minRows && shape->GetDim(1) == columns;
}

const gert::Shape* StorageShape(const gert::StorageShape* shape)
{
    return shape == nullptr ? nullptr : &shape->GetStorageShape();
}

void SetMatrix(gert::Shape* shape, int64_t rows, int64_t columns)
{
    shape->SetDimNum(2);
    shape->SetDim(0, rows);
    shape->SetDim(1, columns);
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingForAfdNativeCombineSend(gert::TilingContext* context)
{
    ShapeConfig config{};
    const auto* x = StorageShape(context->GetInputShape(kX));
    const bool paDeviceRound = IsPaDeviceReturnControl(context->GetInputShape(kReturnControl));
    const auto* modelInput = context->GetInputShape(kX);
    if (!modelInput || !ReadConfig(context->GetAttrs(), config, &modelInput->GetStorageShape()) ||
        (!paDeviceRound && config.expectedSources == deep_ep::afd::kAfdPlanFrozenPa) ||
        (paDeviceRound && (kMaxTokensPerRank != AfdNativeCapacity::kPaCommunicationRoundTokens ||
            (config.expectedSources != deep_ep::afd::kAfdUseFrozenPiece &&
             config.expectedSources != deep_ep::afd::kAfdUseFrozenSources &&
             config.expectedSources != deep_ep::afd::kAfdPlanFrozenPa))) ||
        !IsMatrix(x, 1, config.model.hidden) || !config.ValidRows(x->GetDim(0)) ||
        !IsVector(context->GetInputShape(kWeights), x->GetDim(0)) ||
        !IsMatrix(StorageShape(context->GetInputShape(kRecvSrcMetadata)), config.MaxRecords(), (config.model.topK + 2)) ||
        !IsVector(context->GetInputShape(kRankPrefix), AfdNativeCapacity::PrefixSlots(config.ranks)) ||
        (paDeviceRound ? !IsPaDeviceInbox(context->GetInputShape(kBuffer), config.ranks, config) :
            !IsRegisteredBuffer(context->GetInputShape(kBuffer), config.ranks, config.expectedSources == deep_ep::afd::kAfdUseFrozenDa, config)) ||
        !IsVector(context->GetInputShape(kWorkspace), kNativeWorkspaceBytes) ||
        !IsVector(context->GetInputShape(kDeviceContext), kNativeContextBytes) ||
        !IsVector(context->GetInputShape(kReturnControl), kReturnControlBytes) ||
        !IsMatrix(StorageShape(context->GetOutputShape(kSendBuffer)), config.MaxRecords(), AfdNativeCapacity::ReturnRecordBytes(config.model))) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<AfdNativeCombineSendTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr ||
        context->SetLocalMemorySize(kNativeUbBytes) != ge::GRAPH_SUCCESS ||
        context->SetScheduleMode(kBatchSchedule) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tiling->generation = config.generation;
    tiling->rank = config.rank;
    tiling->expectedSources = config.expectedSources;
    tiling->rows = config.Bounded() ? static_cast<uint32_t>(x->GetDim(0)) : 0;
    tiling->paDeviceRound = static_cast<uint32_t>(paDeviceRound);
    workspace[0] = 0;
    const int cores = AfdNativeCapacity::TransportCores(config.ranks,
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCoreNumAiv());
    if (!cores) return ge::GRAPH_FAILED;
    context->SetBlockDim(cores);
    const auto wire = AfdNativeCapacity::WireKey(config.ranks, config.model.index);
    if (!wire) return ge::GRAPH_FAILED;
    context->SetTilingKey(wire);
    return ge::GRAPH_SUCCESS;
}

struct AfdNativeCombineSendCompileInfo {};
static ge::graphStatus PrepareAfdNativeCombineSend(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AfdAsyncCombineSendV2)
    .Tiling(TilingForAfdNativeCombineSend)
    .TilingParse<AfdNativeCombineSendCompileInfo>(PrepareAfdNativeCombineSend);
}  // namespace optiling

namespace ge {
static graphStatus InferAfdNativeCombineSendShape(gert::InferShapeContext* context)
{
    ShapeConfig config{};
    const auto* modelInput = context->GetInputShape(kX);
    if (!modelInput || !ReadConfig(context->GetAttrs(), config, modelInput)) {
        return GRAPH_FAILED;
    }
    SetMatrix(context->GetOutputShape(kSendBuffer), config.MaxRecords(), AfdNativeCapacity::ReturnRecordBytes(config.model));
    return GRAPH_SUCCESS;
}

static graphStatus InferAfdNativeCombineSendType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kSendBuffer, DT_UINT8);
    return GRAPH_SUCCESS;
}

IMPL_OP(AfdAsyncCombineSendV2)
    .InferShape(InferAfdNativeCombineSendShape)
    .InferDataType(InferAfdNativeCombineSendType);
}  // namespace ge

namespace ops {
class AfdAsyncCombineSendV2 : public OpDef {
public:
    explicit AfdAsyncCombineSendV2(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("recv_src_metadata").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rank_prefix").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("buffer").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("workspace").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("device_context").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("return_control").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("send_buffer").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("physical_ranks").Int();
        this->Attr("rank").Int();
        this->Attr("expected_sources").Int();
        this->Attr("generation").Int();
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(AfdAsyncCombineSendV2);
}  // namespace ops
