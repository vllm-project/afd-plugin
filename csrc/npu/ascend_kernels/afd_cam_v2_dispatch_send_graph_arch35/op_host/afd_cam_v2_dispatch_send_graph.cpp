// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "../op_kernel/cam_v2_role_layout.h"
#include "../op_kernel/afd_native_dispatch_protocol.hpp"
#include "../op_kernel/afd_cam_v2_dispatch_send_graph_tiling.h"
#include "../op_kernel/afd_native_pa_device_round.hpp"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <limits>

namespace {
using namespace AfdCamV2DispatchSendGraphConfig;
using AfdNativeCapacity::DispatchMetadataBytes;

enum Attr { kPhysicalRanks, kRank, kCapacityTokens, kSfTokenStride, kSfHiddenStride, kUsePaSlot, kModelLayer,
    kPaCommRoundTokens };
enum Input { kX, kSf, kTopkIdx, kTopkWeights, kRecvBuffer, kNativeWorkspace, kDeviceContext, kControl,
    kIssueDomain, kTxnCell, kValidTokens };
enum Output { kMetadataSendBuffer, kDstBufferSlotIdx, kDstGsgeIdx };

constexpr uint32_t kExclusiveCoreSchedule = 1;

struct DispatchConfig {
    int64_t ranks;
    int64_t rank;
    int64_t capacityTokens;
    int64_t sfTokenStride;
    int64_t sfHiddenStride;
    bool usePaSlot;
    uint32_t modelLayer;
    uint32_t paCommRoundTokens;
    AfdNativeCapacity::Geometry model;
};

bool ReadConfig(const gert::RuntimeAttrs* attrs, DispatchConfig& config, const gert::Shape* operand)
{
    if (attrs == nullptr) {
        return false;
    }
    const auto* ranks = attrs->GetInt(kPhysicalRanks);
    const auto* rank = attrs->GetInt(kRank);
    const auto* capacity = attrs->GetInt(kCapacityTokens);
    const auto* tokenStride = attrs->GetInt(kSfTokenStride);
    const auto* hiddenStride = attrs->GetInt(kSfHiddenStride);
    const auto* usePaSlot = attrs->GetInt(kUsePaSlot);
    const auto* modelLayer = attrs->GetInt(kModelLayer);
    const auto* roundTokens = attrs->GetInt(kPaCommRoundTokens);
    const auto quantum = roundTokens == nullptr ? 0 : *roundTokens;
    if (quantum != 0 && (!AfdNativeCapacity::ValidPaRoundTokens(quantum) ||
        kMaxTokensPerRank != AfdNativeCapacity::kPaCommunicationRoundTokens ||
        usePaSlot == nullptr || *usePaSlot != 1)) {
        return false;
    }
    if (ranks == nullptr || rank == nullptr || capacity == nullptr || tokenStride == nullptr ||
        hiddenStride == nullptr ||
        !AfdNativeCapacity::ValidWorld(*ranks) ||
        *rank < 0 || *rank >= AfdNativeCapacity::SourceSlots(*ranks) || *capacity < 0 ||
        *capacity > (quantum == 0 ? kMaxTokensPerRank : AfdNativeCapacity::kPaMaxMicrobatchTokens) ||
        (usePaSlot != nullptr && *usePaSlot != 0 && *usePaSlot != 1) ||
        (modelLayer != nullptr && (*modelLayer < 0 || *modelLayer > INT32_MAX))) {
        return false;
    }
    config = {*ranks, *rank, *capacity, *tokenStride, *hiddenStride,
        usePaSlot != nullptr && *usePaSlot == 1, modelLayer ? static_cast<uint32_t>(*modelLayer) : 0,
        static_cast<uint32_t>(quantum), AfdNativeCapacity::kFlash};
    if (!operand || operand->GetDimNum() != 2) return false;
    config.model = AfdNativeCapacity::InputGeometry(operand->GetDim(1));
    if (operand->GetDim(1) != config.model.hidden) return false;
    return true;
}

bool ValidScaleStrides(const DispatchConfig& config)
{
    constexpr auto kMaxStride = std::numeric_limits<int32_t>::max();
    return config.sfTokenStride > 0 && config.sfTokenStride <= kMaxStride &&
        config.sfHiddenStride > 0 && config.sfHiddenStride <= kMaxStride &&
        (config.sfTokenStride == 1 || config.sfHiddenStride == 1);
}

int64_t GetProvidedRows(const gert::Shape* shape, const DispatchConfig& config)
{
    if (shape == nullptr || shape->GetDimNum() != 2 || shape->GetDim(1) != config.model.hidden) {
        return 0;
    }
    const auto rows = shape->GetDim(0);
    return rows > 0 && rows >= config.capacityTokens ? rows : 0;
}

bool IsMatrix(const gert::Shape* shape, int64_t rows, int64_t cols)
{
    return shape != nullptr && shape->GetDimNum() == 2 && shape->GetDim(0) == rows && shape->GetDim(1) == cols;
}

bool IsStorageMatrix(const gert::StorageShape* shape, int64_t rows, int64_t cols)
{
    return shape != nullptr && IsMatrix(&shape->GetStorageShape(), rows, cols);
}

bool IsVectorWithCapacity(const gert::StorageShape* shape, int64_t capacity)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 &&
        shape->GetStorageShape().GetDim(0) >= capacity;
}

bool IsExactVector(const gert::StorageShape* shape, int64_t bytes)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 &&
        shape->GetStorageShape().GetDim(0) == bytes;
}

bool IsRegisteredBuffer(const gert::StorageShape* shape, const DispatchConfig& config, bool fp8)
{
    const auto bytes = config.paCommRoundTokens == 0
        ? AfdNativeCapacity::RegisteredPayloadBytes(config.ranks, fp8, config.model)
        : AfdNativeCapacity::PaDevicePayloadBytes(config.ranks, config.rank, fp8, config.model);
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 &&
        (shape->GetStorageShape().GetDim(0) == bytes ||
         (config.paCommRoundTokens == 0 && config.capacityTokens <= deep_ep::afd::kDaWindowTokens &&
          deep_ep::afd::IsRolePayloadBytes(shape->GetStorageShape().GetDim(0), config.ranks, true, false, false, config.model)));
}

void SetMatrix(gert::Shape* shape, int64_t rows, int64_t cols)
{
    shape->SetDimNum(2);
    shape->SetDim(0, rows);
    shape->SetDim(1, cols);
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingForAfdCamV2DispatchSendGraph(gert::TilingContext* context)
{
    DispatchConfig config{};
    const auto* xStorage = context->GetInputShape(kX);
    const auto* xDesc = context->GetInputDesc(kX);
    const auto* modelInput = context->GetInputShape(kX);
    if (!modelInput || !ReadConfig(context->GetAttrs(), config, &modelInput->GetStorageShape()) || xStorage == nullptr || xDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto rows = GetProvidedRows(&xStorage->GetStorageShape(), config);
    const bool fp8 = xDesc->GetDataType() == ge::DT_FLOAT8_E4M3FN;
    if (rows == 0 || (!fp8 && xDesc->GetDataType() != ge::DT_BF16) || (fp8 && !ValidScaleStrides(config)) ||
        !IsStorageMatrix(context->GetInputShape(kSf), fp8 ? rows : 1, fp8 ? config.model.scalePairs : 1) ||
        !IsStorageMatrix(context->GetInputShape(kTopkIdx), rows, config.model.topK) ||
        !IsStorageMatrix(context->GetInputShape(kTopkWeights), rows, config.model.topK) ||
        !IsRegisteredBuffer(context->GetInputShape(kRecvBuffer), config, fp8) ||
        !IsVectorWithCapacity(context->GetInputShape(kNativeWorkspace), kNativeWorkspaceBytes) ||
        !IsVectorWithCapacity(context->GetInputShape(kDeviceContext), kNativeContextBytes) ||
        !IsVectorWithCapacity(context->GetInputShape(kControl), sizeof(deep_ep::afd::AfdDispatchControl)) ||
        !IsExactVector(context->GetInputShape(kIssueDomain), kIssueDomainBytes) ||
        !IsExactVector(context->GetInputShape(kTxnCell), kTxnCellBytes) ||
        !IsExactVector(context->GetInputShape(kValidTokens), static_cast<int64_t>(sizeof(int32_t))) ||
        !IsStorageMatrix(context->GetOutputShape(kMetadataSendBuffer), rows, DispatchMetadataBytes(fp8, config.model)) ||
        !IsStorageMatrix(context->GetOutputShape(kDstBufferSlotIdx), rows, config.model.topK) ||
        !IsStorageMatrix(context->GetOutputShape(kDstGsgeIdx), rows, config.model.topK) ||
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCoreNumAiv() < kVecCores) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<AfdCamV2DispatchSendGraphTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr ||
        context->SetLocalMemorySize(kNativeUbBytes) != ge::GRAPH_SUCCESS ||
        context->SetScheduleMode(kExclusiveCoreSchedule) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    tiling->capacityTokens = static_cast<int32_t>(config.capacityTokens);
    tiling->rank = static_cast<int32_t>(config.rank);
    tiling->sfTokenStride = fp8 ? static_cast<int32_t>(config.sfTokenStride) : 0;
    tiling->sfHiddenStride = fp8 ? static_cast<int32_t>(config.sfHiddenStride) : 0;
    tiling->usePaSlot = static_cast<uint32_t>(config.usePaSlot);
    tiling->modelLayer = config.modelLayer;
    tiling->paCommRoundTokens = config.paCommRoundTokens;
    workspace[0] = 0;
    context->SetBlockDim(kVecCores);
    const auto wire = AfdNativeCapacity::WireKey(config.ranks, config.model.index);
    if (!wire) return ge::GRAPH_FAILED;
    context->SetTilingKey(2 * wire - 1 + static_cast<uint32_t>(fp8));
    return ge::GRAPH_SUCCESS;
}

struct AfdCamV2DispatchSendGraphCompileInfo {};
static ge::graphStatus PrepareAfdCamV2DispatchSendGraph(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AfdCamV2DispatchSendGraph)
    .Tiling(TilingForAfdCamV2DispatchSendGraph)
    .TilingParse<AfdCamV2DispatchSendGraphCompileInfo>(PrepareAfdCamV2DispatchSendGraph);
}  // namespace optiling

namespace ge {
static graphStatus InferAfdCamV2DispatchSendGraphShape(gert::InferShapeContext* context)
{
    DispatchConfig config{};
    const auto* modelInput = context->GetInputShape(kX);
    if (!modelInput || !ReadConfig(context->GetAttrs(), config, modelInput)) {
        return GRAPH_FAILED;
    }
    const auto rows = GetProvidedRows(context->GetInputShape(kX), config);
    const auto* sf = context->GetInputShape(kSf);
    const bool fp8 = IsMatrix(sf, rows, config.model.scalePairs);
    if (rows == 0 || (fp8 ? !ValidScaleStrides(config) : !IsMatrix(sf, 1, 1)) ||
        !IsMatrix(context->GetInputShape(kTopkIdx), rows, config.model.topK) ||
        !IsMatrix(context->GetInputShape(kTopkWeights), rows, config.model.topK)) {
        return GRAPH_FAILED;
    }
    SetMatrix(context->GetOutputShape(kMetadataSendBuffer), rows, DispatchMetadataBytes(fp8, config.model));
    SetMatrix(context->GetOutputShape(kDstBufferSlotIdx), rows, config.model.topK);
    SetMatrix(context->GetOutputShape(kDstGsgeIdx), rows, config.model.topK);
    return GRAPH_SUCCESS;
}

static graphStatus InferAfdCamV2DispatchSendGraphType(gert::InferDataTypeContext* context)
{
    const auto type = context->GetInputDataType(kX);
    if (type != DT_BF16 && type != DT_FLOAT8_E4M3FN) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(kMetadataSendBuffer, DT_UINT8);
    context->SetOutputDataType(kDstBufferSlotIdx, DT_INT32);
    context->SetOutputDataType(kDstGsgeIdx, DT_INT32);
    return GRAPH_SUCCESS;
}

IMPL_OP(AfdCamV2DispatchSendGraph)
    .InferShape(InferAfdCamV2DispatchSendGraphShape)
    .InferDataType(InferAfdCamV2DispatchSendGraphType);
}  // namespace ge

namespace ops {
class AfdCamV2DispatchSendGraph : public OpDef {
public:
    explicit AfdCamV2DispatchSendGraph(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_FLOAT8_E4M3FN})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("sf").ParamType(REQUIRED).DataType({ge::DT_INT16, ge::DT_INT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .IgnoreContiguous();
        this->Input("topk_idx").ParamType(REQUIRED).DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("topk_weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("recv_buffer").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("native_workspace").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("device_context").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("control").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("issue_domain").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("txn_cell").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("valid_tokens").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("metadata_send_buffer").ParamType(REQUIRED).DataType({ge::DT_UINT8, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("dst_buffer_slot_idx").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("dst_gsge_idx").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->Attr("physical_ranks").Int();
        this->Attr("rank").Int();
        this->Attr("capacity_tokens").Int();
        this->Attr("sf_token_stride").Int();
        this->Attr("sf_hidden_stride").Int();
        this->Attr("use_pa_slot").AttrType(OPTIONAL).Int(0);
        this->Attr("model_layer").AttrType(OPTIONAL).Int(0);
        this->Attr("pa_comm_round_tokens").AttrType(OPTIONAL).Int(0);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(AfdCamV2DispatchSendGraph);
}  // namespace ops
