// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the AFD plugin project
#include "register/op_def_registry.h"

namespace ops {
class GroupedMatmulSwigluQuantV2LayeredMx : public OpDef {
public:
    explicit GroupedMatmulSwigluQuantV2LayeredMx(const char *name) : OpDef(name)
    {
        // The leading inputs follow CANN's native tiling contract. The
        // representative weight and scale describe a single layer's experts.
        // ### PATCH START: device-side layer selection
        Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT4_E2M1, ge::DT_FLOAT8_E4M3FN})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Input("x_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Input("group_list").ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Input("weight").ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E2M1})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ_C0_32});
        Input("weight_scale").ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Input("weight_assist_matrix").ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Input("bias").ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Input("smooth_scale").ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Input("layer_index").ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Input("all_weight").ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E2M1})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ_C0_32});
        Input("all_weight_scale").ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT4_E2M1, ge::DT_FLOAT8_E4M3FN})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Output("y_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // ### PATCH END: device-side layer selection

        Attr("dequant_mode").AttrType(OPTIONAL).Int(2);
        Attr("dequant_dtype").AttrType(OPTIONAL).Int(0);
        Attr("quant_mode").AttrType(OPTIONAL).Int(2);
        Attr("quant_dtype").AttrType(OPTIONAL).Int(0);
        Attr("transpose_weight").AttrType(OPTIONAL).Bool(false);
        Attr("group_list_type").AttrType(OPTIONAL).Int(1);
        Attr("tuning_config").AttrType(OPTIONAL).ListInt({0});
        Attr("swiglu_mode").AttrType(OPTIONAL).Int(0);
        Attr("clamp_limit").AttrType(OPTIONAL).Float(0.0f);
        Attr("glu_alpha").AttrType(OPTIONAL).Float(1.0f);
        Attr("glu_bias").AttrType(OPTIONAL).Float(0.0f);
        Attr("round_mode").AttrType(OPTIONAL).String("rint");
        Attr("scale_alg").AttrType(OPTIONAL).Int(0);
        Attr("dst_type_max").AttrType(OPTIONAL).Float(0.0f);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "grouped_matmul_swiglu_quant_v2_layered_mx");
        AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(GroupedMatmulSwigluQuantV2LayeredMx);
} // namespace ops
