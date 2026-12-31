// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "../op_kernel/cam_v2_role_layout.h"
#include "../op_kernel/afd_native_combine_recv_tiling.h"


#include "../op_kernel/afd_native_pa_device_round.hpp"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
using namespace AfdNativeCombineRecvConfig;

enum Attr {
    kPhysicalRanksAttr, kRankAttr, kNumTokensAttr, kExpectedFAttr, kGenerationAttr, kUsePaSlotAttr, kPaCommRoundTokensAttr
};
enum Input { kTopkIdx, kBuffer, kDeviceContext, kReturnControl };
enum Output { kCombinedX, kCombinedWeights };
constexpr uint32_t kBatchSchedule = 1;

struct ShapeConfig {
    int64_t ranks;
    int32_t rank;
    int32_t numTokens;
    int32_t expectedF;
    uint64_t generation;
    bool usePaSlot;
    int32_t paCommRoundTokens;

    int64_t Rows() const { return numTokens == 0 ? 1 : numTokens; }
    AfdNativeCapacity::Geometry model;
};

bool ReadConfig(const gert::RuntimeAttrs* attrs, ShapeConfig& config, const gert::Shape* operand)
{
    if (attrs == nullptr) {
        return false;
    }
    const auto* ranks = attrs->GetInt(kPhysicalRanksAttr);
    const auto* rank = attrs->GetInt(kRankAttr);
    const auto* numTokens = attrs->GetInt(kNumTokensAttr);
    const auto* expectedF = attrs->GetInt(kExpectedFAttr);
    const auto* generation = attrs->GetInt(kGenerationAttr);
    const auto* usePaSlot = attrs->GetInt(kUsePaSlotAttr);
    const auto* paCommRoundTokens = attrs->GetInt(kPaCommRoundTokensAttr);
    const auto roundSize = paCommRoundTokens == nullptr ? 0 : *paCommRoundTokens;
    const bool pa = roundSize != 0;
    if (pa && (!AfdNativeCapacity::ValidPaRoundTokens(roundSize) || kMaxTokensPerRank != kPaCommRoundTokens ||
            (usePaSlot != nullptr && *usePaSlot != 0))) {
        return false;
    }
    if (ranks == nullptr || rank == nullptr || numTokens == nullptr || expectedF == nullptr || generation == nullptr ||
        !AfdNativeCapacity::ValidWorld(*ranks) || *rank < 0 || *rank >= AfdNativeCapacity::SourceSlots(*ranks) ||
        *numTokens < 0 || *numTokens > (pa ? kPaMaxTokensPerRank : kMaxTokensPerRank) || *generation == 0 ||
        (pa && !AfdNativeCapacity::ValidPaBaseGeneration(
            static_cast<uint64_t>(*generation), static_cast<int32_t>(roundSize)))) {
        return false;
    }
    const int64_t allowedF = (int64_t{1} << AfdNativeCapacity::FfnRanks(*ranks)) - 1;
    if (*expectedF < 0 || *expectedF > allowedF || (pa && *expectedF != allowedF) ||
        (usePaSlot != nullptr && *usePaSlot != 0 && (*usePaSlot != 1 || *expectedF != allowedF))) {
        return false;
    }
    // The mask indexes FFN ranks relative to the first FFN partition.
    config = {*ranks, static_cast<int32_t>(*rank), static_cast<int32_t>(*numTokens),
        static_cast<int32_t>(*expectedF), static_cast<uint64_t>(*generation),
        usePaSlot != nullptr && *usePaSlot == 1, static_cast<int32_t>(roundSize), AfdNativeCapacity::kFlash};
    if (!operand || operand->GetDimNum() != 1) return false;
    config.model = deep_ep::afd::ReturnGeometry(operand->GetDim(0), config.ranks);
    return true;
}

bool IsVector(const gert::StorageShape* shape, int64_t minSize)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 &&
        shape->GetStorageShape().GetDim(0) >= minSize;
}

bool IsRegisteredBuffer(const gert::StorageShape* shape, const ShapeConfig& config)
{
    if (shape == nullptr || shape->GetStorageShape().GetDimNum() != 1) {
        return false;
    }
    const auto bytes = shape->GetStorageShape().GetDim(0);
    return config.paCommRoundTokens != 0 ?
        bytes == AfdNativeCapacity::PaDevicePayloadBytes(config.ranks, config.rank, false, config.model) :
        (AfdNativeCapacity::IsRegisteredPayloadBytes(bytes, config.ranks, config.model) ||
         (config.numTokens <= deep_ep::afd::kDaWindowTokens &&
          deep_ep::afd::IsRolePayloadBytes(bytes, config.ranks, true, false, false, config.model)));
}

bool IsReturnControl(const gert::StorageShape* shape, const ShapeConfig& config)
{
    constexpr auto kPaBytes = static_cast<int64_t>(deep_ep::afd::kAfdPaDeviceReturnControlBytes);
    return config.paCommRoundTokens != 0 ?
        IsVector(shape, kPaBytes) && shape->GetStorageShape().GetDim(0) == kPaBytes :
        IsVector(shape, kReturnControlBytes);
}

bool IsMatrix(const gert::Shape* shape, int64_t rows, int64_t columns)
{
    return shape != nullptr && shape->GetDimNum() == 2 && shape->GetDim(0) == rows && shape->GetDim(1) == columns;
}

bool IsStorageMatrix(const gert::StorageShape* shape, int64_t rows, int64_t columns)
{
    return shape != nullptr && IsMatrix(&shape->GetStorageShape(), rows, columns);
}

void SetMatrix(gert::Shape* shape, int64_t rows, int64_t columns)
{
    shape->SetDimNum(2);
    shape->SetDim(0, rows);
    shape->SetDim(1, columns);
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingForAfdNativeCombineRecv(gert::TilingContext* context)
{
    ShapeConfig config{};
    const auto* modelInput = context->GetInputShape(kBuffer);
    if (!modelInput || !ReadConfig(context->GetAttrs(), config, &modelInput->GetStorageShape()) ||
        !IsStorageMatrix(context->GetInputShape(kTopkIdx), config.Rows(), config.model.topK) ||
        !IsRegisteredBuffer(context->GetInputShape(kBuffer), config) ||
        !IsVector(context->GetInputShape(kDeviceContext), kNativeContextBytes) ||
        !IsReturnControl(context->GetInputShape(kReturnControl), config) ||
        !IsStorageMatrix(context->GetOutputShape(kCombinedX), config.Rows(), config.model.hidden) ||
        !IsStorageMatrix(context->GetOutputShape(kCombinedWeights), config.Rows(), config.model.topK)) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<AfdNativeCombineRecvTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr ||
        context->SetLocalMemorySize(kNativeUbBytes) != ge::GRAPH_SUCCESS ||
        context->SetScheduleMode(kBatchSchedule) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tiling->generation = config.generation;
    tiling->rank = config.rank;
    tiling->numTokens = config.numTokens;
    tiling->expectedF = config.expectedF;
    tiling->usePaSlot = static_cast<uint32_t>(config.usePaSlot);
    tiling->paCommRoundTokens = config.paCommRoundTokens;
    workspace[0] = 0;
    const int cores = AfdNativeCapacity::AttentionTransportCores(config.ranks, config.model.index,
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCoreNumAiv(), config.numTokens);
    if (!cores) return ge::GRAPH_FAILED;
    context->SetBlockDim(cores);
    const auto wire = AfdNativeCapacity::WireKey(config.ranks, config.model.index);
    if (!wire) return ge::GRAPH_FAILED;
    context->SetTilingKey(wire);
    return ge::GRAPH_SUCCESS;
}

struct AfdNativeCombineRecvCompileInfo {};
static ge::graphStatus PrepareAfdNativeCombineRecv(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AfdAsyncCombineRecvV2)
    .Tiling(TilingForAfdNativeCombineRecv)
    .TilingParse<AfdNativeCombineRecvCompileInfo>(PrepareAfdNativeCombineRecv);
}  // namespace optiling

namespace ge {
static graphStatus InferAfdNativeCombineRecvShape(gert::InferShapeContext* context)
{
    ShapeConfig config{};
    const auto* modelInput = context->GetInputShape(kBuffer);
    if (!modelInput || !ReadConfig(context->GetAttrs(), config, modelInput) || !IsMatrix(context->GetInputShape(kTopkIdx), config.Rows(), config.model.topK)) {
        return GRAPH_FAILED;
    }
    SetMatrix(context->GetOutputShape(kCombinedX), config.Rows(), config.model.hidden);
    SetMatrix(context->GetOutputShape(kCombinedWeights), config.Rows(), config.model.topK);
    return GRAPH_SUCCESS;
}

static graphStatus InferAfdNativeCombineRecvType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kCombinedX, DT_BF16);
    context->SetOutputDataType(kCombinedWeights, DT_FLOAT);
    return GRAPH_SUCCESS;
}

IMPL_OP(AfdAsyncCombineRecvV2)
    .InferShape(InferAfdNativeCombineRecvShape)
    .InferDataType(InferAfdNativeCombineRecvType);
}  // namespace ge

namespace ops {
class AfdAsyncCombineRecvV2 : public OpDef {
public:
    explicit AfdAsyncCombineRecvV2(const char* name) : OpDef(name)
    {
        this->Input("topk_idx").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("buffer").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("device_context").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("return_control").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("combined_x").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("combined_weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("physical_ranks").Int();
        this->Attr("rank").Int();
        this->Attr("num_tokens").Int();
        this->Attr("expected_f").Int();
        this->Attr("generation").Int();
        this->Attr("use_pa_slot").AttrType(OPTIONAL).Int(0);
        this->Attr("pa_comm_round_tokens").AttrType(OPTIONAL).Int(0);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(AfdAsyncCombineRecvV2);
}  // namespace ops
