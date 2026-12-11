/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_swiglu_quant_v2_basic_tiling.h
 * \brief
 */

#ifndef GROUPED_MATMUL_SWIGLU_QUANT_V2_BASIC_TILING_H
#define GROUPED_MATMUL_SWIGLU_QUANT_V2_BASIC_TILING_H

#include <exe_graph/runtime/tiling_context.h>
#include <graph/utils/type_utils.h>
#include "grouped_quant_matmul_tiling.h"
#include "../../grouped_matmul_swiglu_quant_v2_host_utils.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
#include "../grouped_matmul_swiglu_quant_v2_tiling.h"
#include "../../../op_kernel/arch35/grouped_matmul_swiglu_quant_v2_tensor_api_tiling_data.h"

namespace optiling {
using namespace Ops::Transformer::OpTiling;
class GroupedMatmulSwigluQuantV2Tiling950 : public GroupedQmmTiling {
public:
    explicit GroupedMatmulSwigluQuantV2Tiling950(gert::TilingContext* context)
        : GroupedQmmTiling(context)
    {
        Reset();
    }
    ~GroupedMatmulSwigluQuantV2Tiling950() override = default;

    void Reset(gert::TilingContext* context) override
    {
        GroupedQmmTiling::Reset(context);
        Reset();
    }

protected:
    const char* GetOpType() const override
    {
        return "GroupedMatmulSwigluQuantV2";
    }
    ge::graphStatus GetPlatformInfo() override;
    // 0、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 1、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 2、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;
    // 3、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 4、保存Tiling数据
    ge::graphStatus PostTiling() override;
    void Reset() override;
    void SetKernelType();
    ge::graphStatus GetWorkspaceSize() override;

private:
    bool IsSplitSwigluMode() const
    {
        constexpr int64_t SPLIT_SWIGLU_MODE = 2;
        return swigluParams_.swigluMode == SPLIT_SWIGLU_MODE;
    }
    bool AnalyzeV3Attrs();
    bool AnalyzeV3Dtype();
    bool AnalyzeV3Inputs();
    bool CheckV3ShapeAndScale(const gert::Shape& xShape, const gert::Shape& weightShape,
                              const gert::Shape& weightStorageShape, const gert::Shape& weightScaleShape,
                              const gert::Shape& groupListShape) const;
    bool CheckV3OutputShape() const;
    bool IsTensorApiCapable() const;
    bool AnalyzeAttrs() override;
    bool AnalyzeDtype() override;
    bool AnalyzeInputs() override;
    bool GetInputShapes(const gert::Shape*& xShape, const gert::Shape*& wShape, const gert::Shape*& wScaleShape);
    bool GetAndCheckXScaleShape(const gert::Shape*& xScaleShape);
    bool CheckMxPerGroupShape(const gert::Shape& xScaleShape, const gert::Shape& wScaleShape, size_t weightCount,
                              bool isMultiWeightNz);
    int64_t LogQuantParams();
    bool SetQuantModeForGMMSwigluQuant(const gert::Shape& wScaleShape, const gert::Shape& xScaleShape);
    bool CheckShapeForMxQuant(const gert::Shape& x1ScaleShape, const gert::Shape& x2ScaleShape);
    bool CheckDtype();
    bool CheckDims(const gert::Shape& xShape, const gert::Shape& wShape) const;
    bool IsFp4(ge::DataType dtype) const;
    bool IsFp8(ge::DataType dtype) const;
    bool IsFp4Input() const;
    bool IsFp8Input();
    bool IsMXFp8Input() const;
    bool IsMxFp4WeightNz() const;
    bool IsMxFp8WeightNz() const;
    bool IsMxWeightNzMultiTensor(const gert::Shape& wShape) const;
    bool CheckMxFp4WeightNzShape(const gert::Shape& xShape, const gert::Shape& wShape) const;
    ge::graphStatus CalWeightNzL1Tiling();
    ge::graphStatus CalWeightNzL1Depth(uint64_t leftL1Size);
    uint64_t GetWeightNzDepthWithHighBW(uint64_t mnL1) const;
    void ModifyWeightNzDepthForUnalign(uint64_t leftL1Size, uint64_t baseASize, uint64_t baseBSize,
                                       uint64_t baseScaleABSize);
    ge::graphStatus CalWeightNzScaleFactors();
    ge::graphStatus CalBaseSizesAndScaleInit(uint64_t& baseScaleASize, uint64_t& baseScaleBSize, uint32_t& scaleInit);
    ge::graphStatus CalScaleFactors(uint64_t baseScaleASize, uint64_t baseScaleBSize, uint32_t scaleInit);
    // add for pertoken quant mode
    bool AnalyzeAttrsPertoken();
    bool IsB8(ge::DataType dtype);
    bool CheckDtypePertoken();
    bool AnalyzeInputsPertoken();
    bool CheckPertokenWeightNzShape(const gert::Shape& wShape, const gert::Shape& wStorageShape) const;
    ge::graphStatus DoOpTilingPertoken();
    int64_t LogPertokenQuantParams();
    bool CheckCoreNum() const override;
    bool CheckWeightNdDtype();
    bool CheckQuantDtypeByFormat(ge::DataType quantDtype, ge::Format weightFormat);
    bool ValidateAttrsCommon();
    bool LoadDescsAndDtypes();
    bool CheckWeightNzDtype(const gert::Shape& xShape, const gert::Shape& wShape, ge::Format weightFormat);
    bool ValidateDtypeAndQuantParams(const gert::Shape& xShape, const gert::Shape& wShape,
                                     const gert::Shape& wScaleShape, const gert::Shape& xScaleShape);
    GMMSwigluQuantTilingDataParams tilingData_;
    bool isMxWeightNzMultiTensor_ = false;
    ::GMMSwigluQuantSwigluParams swigluParams_;
    GroupedMatmulSwigluQuantV2TensorApi::GMMSwigluQuantV2TensorApiTilingData tensorApiTilingData_;
    uint32_t aivNum_ = 0;
    bool useTensorApi_ = false;

    const std::vector<ge::DataType> quantDtypeSupportList = {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2,
                                                             ge::DT_FLOAT4_E2M1};
    const std::vector<ge::DataType> quantDtypeMxFp4NzSupportList = {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT4_E2M1,
                                                                    ge::DT_FLOAT4_E1M2};
};
} // namespace optiling

#endif
