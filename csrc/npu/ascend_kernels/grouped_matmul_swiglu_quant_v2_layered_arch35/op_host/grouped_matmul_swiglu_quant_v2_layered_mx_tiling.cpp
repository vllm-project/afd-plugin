/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstring>
#include "platform/platform_infos_def.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "err/ops_err.h"
#include "op_tiling/arch35/grouped_matmul_swiglu_quant_v2_basic_tiling.h"
#include "op_tiling/arch35/grouped_matmul_swiglu_quant_v2_basic_api_tiling.h"
#include "op_tiling/arch35/grouped_matmul_swiglu_quant_v2_weight_quant_tiling.h"


namespace optiling {
REGISTER_OPS_TILING_TEMPLATE(GroupedMatmulSwigluQuantV2LayeredMx, GroupedMatmulSwigluQuantV2Tiling950, 2);
REGISTER_OPS_TILING_TEMPLATE(GroupedMatmulSwigluQuantV2LayeredMx, GroupedMatmulSwigluQuantV2WeightQuantTiling, 3);
REGISTER_OPS_TILING_TEMPLATE(GroupedMatmulSwigluQuantV2LayeredMx, GroupedMatmulSwigluQuantV2BasicApiTiling950, 4);
} // namespace optiling


namespace optiling {
ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForAFDSwiglu(gert::TilingParseContext* context)
{
    // get info
    OP_CHECK_IF(
        context == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("GroupedMatmulSwigluQuantV2", "context", "does not support nullptr"),
        return ge::GRAPH_FAILED);
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto compileInfoPtr = context->GetCompiledInfo<GMMSwigluV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->aicNum_ = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->aivNum_ = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->npuArch_ = static_cast<int32_t>(ascendcPlatform.GetCurNpuArch());
    std::string platformRes;
    platformInfoPtr->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_data_move_l12bt", platformRes);
    compileInfoPtr->supportL12BtBf16 = (platformRes.find("bf16") != std::string::npos);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize_);
    OP_LOGD(context->GetNodeName(), "ubSize is %lu, aicNum is %u.", compileInfoPtr->ubSize_, compileInfoPtr->aicNum_);
    return ge::GRAPH_SUCCESS;
}


static ge::graphStatus LayeredMxTiling(gert::TilingContext *context)
{
    auto x = context->GetRequiredInputDesc(0);
    auto w = context->GetDynamicInputDesc(3, 0);
    if (x == nullptr || w == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const bool mixed = x->GetDataType() == ge::DT_FLOAT8_E4M3FN &&
                       w->GetDataType() == ge::DT_FLOAT4_E2M1;
    ge::graphStatus status;
    std::vector<int32_t> templates{2};
    if (mixed) {
        templates = {3};
    } else if (ge::GetPrimaryFormat(w->GetFormat().GetStorageFormat()) == ge::FORMAT_ND) {
        templates = {4, 2};
    }
    status = Ops::Transformer::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context, templates);

    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    // ### PATCH START: pass the layer-list length after native tiling data.
    uint64_t layers = 0;
    while (context->GetDynamicInputDesc(9, layers) != nullptr) {
        ++layers;
    }
    auto *raw = context->GetRawTilingData();
    size_t size = raw->GetDataSize();
    const auto key = context->GetTilingKey();
    if (!mixed && (key == 16 || key == 17)) {
        // The 9.2 native mode-0 Tensor API consumes the prefix before V3's swigluParams.
        using NativeData = GroupedMatmulSwigluQuantV2TensorApi::GMMSwigluQuantV2TensorApiTilingData;
        size = offsetof(NativeData, swigluParams);
    }
    if (layers == 0 || size % alignof(uint64_t) != 0 ||
        size > raw->GetCapacity() || raw->GetCapacity() - size < sizeof(layers)) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(static_cast<uint8_t *>(raw->GetData()) + size, &layers, sizeof(layers));
    raw->SetDataSize(size + sizeof(layers));
    // ### PATCH END: pass the layer-list length after native tiling data.
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GroupedMatmulSwigluQuantV2LayeredMx)
    .Tiling(LayeredMxTiling)
    .TilingParse<GMMSwigluV2CompileInfo>(TilingPrepareForAFDSwiglu);
} // namespace optiling
