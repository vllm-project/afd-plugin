// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "../op_kernel/afd_native_pa_device_round.hpp"
#include "../op_kernel/afd_native_capacity.h"
#include "../op_kernel/afd_native_ffn_active.hpp"
#include "../op_kernel/afd_native_ffn_piece_plan_tiling.h"
#include "register/op_def_registry.h"

namespace {
using namespace AfdNativeFfnPiecePlanConfig;
enum Input { kBuffer, kWorkspace, kControl, kReturnControl };
enum Output { kRankPrefix, kExpertPrefix, kPlan };
constexpr int64_t kDispatchControlBytes = AfdNativeCapacity::kControlPlaneBytes;

struct ShapeConfig {
    int64_t ranks;
    int64_t rank;
    int64_t qalloc;
};

bool ReadConfig(const gert::RuntimeAttrs* attrs, ShapeConfig& config)
{
    if (attrs == nullptr) {
        return false;
    }
    const auto* ranks = attrs->GetInt(0);
    const auto* rank = attrs->GetInt(1);
    const auto* qalloc = attrs->GetInt(2);
    if (ranks == nullptr || rank == nullptr || qalloc == nullptr ||
        (*ranks != 4 && *ranks != 8) || *rank < *ranks / 2 || *rank >= *ranks) {
        return false;
    }
    const int64_t maxPadded = *ranks / 2 * AfdNativeCapacity::kMaxTokensPerRank * AfdNativeCapacity::kTopK +
        AfdNativeCapacity::kFlash.LocalExperts(*ranks) * (kAlignment - 1);
    const int64_t maxAligned = (maxPadded + kAlignment - 1) / kAlignment * kAlignment;
    if (*qalloc <= 0 || *qalloc > maxAligned || *qalloc % kAlignment != 0) {
        return false;
    }
    config = {*ranks, *rank, *qalloc};
    return true;
}

int64_t VectorSize(const gert::StorageShape* shape)
{
    if (shape == nullptr || shape->GetStorageShape().GetDimNum() != 1) {
        return -1;
    }
    return shape->GetStorageShape().GetDim(0);
}

bool IsType(const gert::CompileTimeTensorDesc* desc, ge::DataType dtype)
{
    return desc != nullptr && desc->GetDataType() == dtype;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingForAfdFfnPiecePlanV2(gert::TilingContext* context)
{
    ShapeConfig config{};
    if (!ReadConfig(context->GetAttrs(), config) ||
        VectorSize(context->GetInputShape(kWorkspace)) != deep_ep::afd::kAfdFfnWorkspaceBytes ||
        VectorSize(context->GetInputShape(kControl)) != kDispatchControlBytes ||
        (VectorSize(context->GetInputShape(kReturnControl)) != kReturnControlBytes &&
         VectorSize(context->GetInputShape(kReturnControl)) != deep_ep::afd::kAfdPaDeviceReturnControlBytes) ||
        VectorSize(context->GetOutputShape(kRankPrefix)) != config.ranks ||
        VectorSize(context->GetOutputShape(kExpertPrefix)) != AfdNativeCapacity::kFlash.LocalExperts(config.ranks) ||
        VectorSize(context->GetOutputShape(kPlan)) != kResultWords ||
        !IsType(context->GetInputDesc(kBuffer), ge::DT_UINT8) ||
        !IsType(context->GetInputDesc(kWorkspace), ge::DT_UINT8) ||
        !IsType(context->GetInputDesc(kControl), ge::DT_UINT8) ||
        !IsType(context->GetInputDesc(kReturnControl), ge::DT_UINT8) ||
        !IsType(context->GetOutputDesc(kRankPrefix), ge::DT_INT32) ||
        !IsType(context->GetOutputDesc(kExpertPrefix), ge::DT_INT32) ||
        !IsType(context->GetOutputDesc(kPlan), ge::DT_INT64)) {
        return ge::GRAPH_FAILED;
    }
    const auto bytes = VectorSize(context->GetInputShape(kBuffer));
    if (!AfdNativeCapacity::IsRegisteredPayloadBytes(bytes, config.ranks) &&
        !AfdNativeCapacity::IsPaDeviceFInputBytes(bytes, config.ranks)) {
        return ge::GRAPH_FAILED;
    }
    const bool fp8 = bytes == AfdNativeCapacity::RegisteredPayloadBytes(config.ranks, true) ||
        bytes == AfdNativeCapacity::PaDevicePayloadBytes(config.ranks, config.rank, true);
    auto* tiling = context->GetTilingData<AfdNativeFfnPiecePlanTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->rank = static_cast<uint32_t>(config.rank);
    tiling->qalloc = static_cast<uint32_t>(config.qalloc);
    workspace[0] = 0;
    context->SetBlockDim(1);
    context->SetTilingKey((config.ranks == 4 ? 1 : 3) + static_cast<uint32_t>(fp8));
    return ge::GRAPH_SUCCESS;
}

struct AfdNativeFfnPiecePlanCompileInfo {};
static ge::graphStatus PrepareAfdFfnPiecePlanV2(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AfdFfnPiecePlanV2)
    .Tiling(TilingForAfdFfnPiecePlanV2)
    .TilingParse<AfdNativeFfnPiecePlanCompileInfo>(PrepareAfdFfnPiecePlanV2);
}  // namespace optiling

namespace ge {
static graphStatus InferAfdFfnPiecePlanV2Shape(gert::InferShapeContext* context)
{
    ShapeConfig config{};
    if (!ReadConfig(context->GetAttrs(), config)) {
        return GRAPH_FAILED;
    }
    auto* rank_prefix = context->GetOutputShape(kRankPrefix);
    auto* expert_prefix = context->GetOutputShape(kExpertPrefix);
    auto* plan = context->GetOutputShape(kPlan);
    rank_prefix->SetDimNum(1);
    rank_prefix->SetDim(0, config.ranks);
    expert_prefix->SetDimNum(1);
    expert_prefix->SetDim(0, AfdNativeCapacity::kFlash.LocalExperts(config.ranks));
    plan->SetDimNum(1);
    plan->SetDim(0, kResultWords);
    return GRAPH_SUCCESS;
}

static graphStatus InferAfdFfnPiecePlanV2Type(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kRankPrefix, DT_INT32);
    context->SetOutputDataType(kExpertPrefix, DT_INT32);
    context->SetOutputDataType(kPlan, DT_INT64);
    return GRAPH_SUCCESS;
}

IMPL_OP(AfdFfnPiecePlanV2)
    .InferShape(InferAfdFfnPiecePlanV2Shape)
    .InferDataType(InferAfdFfnPiecePlanV2Type);
}  // namespace ge

namespace ops {
class AfdFfnPiecePlanV2 : public OpDef {
public:
    explicit AfdFfnPiecePlanV2(const char* name) : OpDef(name)
    {
        this->Input("buffer").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("native_workspace").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("control").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("return_control").ParamType(REQUIRED).DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("rank_prefix").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("expert_prefix").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("plan").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("physical_ranks").Int();
        this->Attr("rank").Int();
        this->Attr("qalloc").Int();
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(AfdFfnPiecePlanV2);
}  // namespace ops
