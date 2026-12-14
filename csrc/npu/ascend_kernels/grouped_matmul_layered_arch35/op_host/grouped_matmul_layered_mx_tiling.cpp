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
#include "op_tiling/arch35/grouped_quant_basic_api_matmul_tiling.h"
#include "op_tiling/arch35/grouped_weight_quant_batch_matmul_tiling.h"

namespace optiling {
ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForAFDGroupedMatmul(gert::TilingParseContext *context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto compileInfoPtr = context->GetCompiledInfo<GMMCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2Size);

    OP_CHECK_IF((compileInfoPtr->npuArch != NpuArch::DAV_3510 && compileInfoPtr->aivNum == 0),
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                            "platform info is invalid, aicNum=%u, aivNum=%u, ubSize=%lu, l1Size=%lu, "
                                            "l0CSize=%lu, l0ASize=%lu, l0BSize=%lu",
                                            compileInfoPtr->aicNum, compileInfoPtr->aivNum, compileInfoPtr->ubSize,
                                            compileInfoPtr->l1Size, compileInfoPtr->l0CSize, compileInfoPtr->l0ASize,
                                            compileInfoPtr->l0BSize),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF((compileInfoPtr->aicNum == 0 || compileInfoPtr->ubSize == 0 || compileInfoPtr->l1Size == 0 ||
                 compileInfoPtr->l0CSize == 0 || compileInfoPtr->l0ASize == 0 || compileInfoPtr->l0BSize == 0),
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                            "platform info is invalid, aicNum=%u, aivNum=%u, ubSize=%lu, l1Size=%lu, "
                                            "l0CSize=%lu, l0ASize=%lu, l0BSize=%lu",
                                            compileInfoPtr->aicNum, compileInfoPtr->aivNum, compileInfoPtr->ubSize,
                                            compileInfoPtr->l1Size, compileInfoPtr->l0CSize, compileInfoPtr->l0ASize,
                                            compileInfoPtr->l0BSize),
                return ge::GRAPH_FAILED);

    OP_LOGI(context->GetNodeName(), "Parse compile info success, soc: %d",
            static_cast<int>(compileInfoPtr->socVersion));
    return ge::GRAPH_SUCCESS;
}


static ge::graphStatus LayeredMxTiling(gert::TilingContext *context)
{
    auto x = context->GetDynamicInputDesc(0, 0);
    auto w = context->GetDynamicInputDesc(1, 0);
    if (x == nullptr || w == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const bool mixed = x->GetDataType() == ge::DT_FLOAT8_E4M3FN &&
                       w->GetDataType() == ge::DT_FLOAT4_E2M1;
    ge::graphStatus status;
    if (mixed) {
        GroupedWeightQuantBatchMatmulTiling tiling;
        status = tiling.SetTiling(context) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
    } else {
        status = Ops::Transformer::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context, {0, 1});
    }

    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    // ### PATCH START: pass the layer-list length after native tiling data.
    uint64_t layers = 0;
    while (context->GetDynamicInputDesc(10, layers) != nullptr) {
        ++layers;
    }
    auto *raw = context->GetRawTilingData();
    const size_t size = raw->GetDataSize();
    if (layers == 0 || size % alignof(uint64_t) != 0 ||
        size > raw->GetCapacity() || raw->GetCapacity() - size < sizeof(layers)) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(static_cast<uint8_t *>(raw->GetData()) + size, &layers, sizeof(layers));
    raw->SetDataSize(size + sizeof(layers));
    // ### PATCH END: pass the layer-list length after native tiling data.
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GroupedMatmulLayeredMx)
    .Tiling(LayeredMxTiling)
    .TilingParse<GMMCompileInfo>(TilingPrepareForAFDGroupedMatmul);
} // namespace optiling
