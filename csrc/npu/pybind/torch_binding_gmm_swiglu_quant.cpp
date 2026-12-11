// SPDX-License-Identifier: MIT
// Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
// Copyright contributors to the AFD plugin project
//
// Adapted from cam_async/src/comm_operator/pybind/gmm_swiglu_quant_v2_layered.cpp.
// Registered under the plugin-owned afd_ascend namespace (umdk uses
// umdk_cam_op_lib). The ACLNN call, output allocation, and Meta/autograd
// dispatch are retained; only the namespace and the schema lookup name change.

#include <torch/extension.h>
#include <torch/library.h>
#include <cmath>
#include <limits>

#include "pytorch_extension/op_api_common.h"
#include "grouped_matmul_swiglu_quant_v2_layered/op_api/aclnn_grouped_matmul_swiglu_quant_v2_layered.h"
#include "layered_group_list.h"
#ifdef AFD_ASCEND_950
#include "utils/op_host/op_api/aclnn_layered_mx.h"
#endif

namespace afd_plugin::gmm_swiglu_quant {
namespace {

using tensor_list = std::vector<at::Tensor>;

// quantMode == 2 selects mx-style quantization (per-64-block scale pairs).
constexpr int64_t QUANT_MODE_MX = 2;

void check_swiglu_limit(double swigluLimit, const at::TensorList &allWeight) {
  TORCH_CHECK(std::isfinite(swigluLimit) && swigluLimit >= 0.0 &&
                  swigluLimit <= std::numeric_limits<float>::max(),
              "swiglu_limit must be finite, nonnegative and representable as float32");
  TORCH_CHECK(swigluLimit == 0.0 || allWeight[0].scalar_type() == at::kInt,
              "positive swiglu_limit supports packed INT4 weights (A8W4/A4W4) only");
}

// Source: gmm_swiglu_quant_v2_layered.cpp::AllocSwigluQuantOutputs.
// Output shapes follow the op infershape: m from x_scale dim0, n from the
// per-channel weight scale last dim (halved by swiglu).
void AllocSwigluQuantOutputs(const at::Tensor &x, const at::Tensor &weight,
                             const at::Tensor &xScale,
                             const at::TensorList &allWeightScale,
                             const int64_t quantMode, at::Tensor &yOut,
                             at::Tensor &yScaleOut) {
  int64_t m = xScale.size(0);
#ifdef AFD_ASCEND_950
  constexpr int64_t outputs_per_scale_pair = 64;
  const auto dtype = x.scalar_type();
  const bool packed = dtype == at::ScalarType::Float4_e2m1fn_x2;
  const bool mixed = dtype == at::ScalarType::Float8_e4m3fn &&
                     weight.scalar_type() == at::ScalarType::Float4_e2m1fn_x2;
  const int64_t width = mixed ? weight.size(1) : weight.size(2) * (packed ? 2 : 1);
  TORCH_CHECK(width % (packed ? 4 : 2) == 0, "MX SwiGLU output width is incompatible with its dtype");
  const int64_t output_width = width / 2;
  yOut = at::empty({m, packed ? output_width / 2 : output_width}, xScale.options().dtype(dtype));
  yScaleOut = at::empty({m, (output_width + outputs_per_scale_pair - 1) / outputs_per_scale_pair, 2},
                        xScale.options().dtype(at::ScalarType::Float8_e8m0fnu));
#else
  int64_t n = allWeightScale[0].size(-1);
  int64_t nAfterHalve = n / 2;
  yOut = at::empty({m, nAfterHalve}, xScale.options().dtype(at::kChar));
  if (quantMode == QUANT_MODE_MX) {
    // mx-style quant: per-64-block scale pairs
    int64_t nAfterSplit = (nAfterHalve + 63) / 64;
    yScaleOut = at::empty({m, nAfterSplit, 2},
                          xScale.options().dtype(at::kFloat));
  } else {
    yScaleOut = at::empty({m}, xScale.options().dtype(at::kFloat));
  }
#endif
}

// Source: gmm_swiglu_quant_v2_layered.cpp::cam_gmm_swiglu_quant_v2_layered_impl.
// AFD adaptation: the layered list/layer-index contract is stated explicitly here,
// as the sibling layered GMM binding does, so a malformed call fails at the
// binding with a named argument instead of deep inside the op_api or on device.
// The op_api re-checks these properties; this is the layer that produces a
// usable Python error and keeps the Meta path honest (Meta never reaches the
// op_api at all).
void check_lists(const at::TensorList &allWeight,
                 const at::TensorList &allWeightScale,
                 const at::TensorList &allWeightAssistMatrix,
                 const at::Tensor &layerIndex) {
  // Every all_* list holds one element per layer, so their lengths must agree.
  TORCH_CHECK(!allWeight.empty() && !allWeightScale.empty(),
              "all_weight and all_weight_scale must be non-empty lists");
  const size_t layer_count = allWeight.size();
  TORCH_CHECK(allWeightScale.size() == layer_count,
              "all_weight and all_weight_scale must have the same length; got ",
              allWeight.size(), " and ", allWeightScale.size());
  // An absent assist matrix is expressed as an empty list; A8W4 requires it.
  TORCH_CHECK(allWeightAssistMatrix.empty() ||
                  allWeightAssistMatrix.size() == layer_count,
              "all_weight_assist_matrix must be empty or have the same length as "
              "all_weight; got ",
              allWeightAssistMatrix.size(), " and ", layer_count);
  TORCH_CHECK(layerIndex.defined() && layerIndex.scalar_type() == at::kLong &&
                  layerIndex.numel() == 1,
              "layer_index must be a one-element int64 tensor");
  for (size_t i = 0; i < layer_count; ++i) {
    TORCH_CHECK(allWeight[i].sizes() == allWeight[0].sizes(),
                "all_weight[", i, "] must match all_weight[0]");
  }
}

// Source: gmm_swiglu_quant_v2_layered.cpp::cam_gmm_swiglu_quant_v2_layered_impl_npu.
tensor_list impl_npu(
    const at::Tensor &x, const at::TensorList &allWeight,
    const at::TensorList &allWeightScale,
    const at::TensorList &allWeightAssistMatrix, const at::Tensor &xScale,
    const at::Tensor &groupList, const at::Tensor &layerIndex,
    const int64_t dequantMode, const int64_t quantMode,
    const int64_t groupListType,
    const c10::optional<std::vector<int64_t>> &tuningConfigOptional,
    const double swigluLimit) {
  check_lists(allWeight, allWeightScale, allWeightAssistMatrix, layerIndex);
  check_swiglu_limit(swigluLimit, allWeight);
  // Pin the NPU device to the one the tensors live on, before the first device
  // operation below (the output allocation and the kernel launch both touch the
  // device). Without this the current device stays at the process default even
  // when the inputs are elsewhere, and EXEC_NPU_CMD derives its stream from the
  // current device - so the kernel would launch in one device's context while
  // holding another's addresses, faulting as an MTE DDR address error. The
  // layered GMM binding carries the same guard for the same reason.
  const c10::OptionalDeviceGuard device_guard(at::device_of(x));

  c10::optional<at::IntArrayRef> tuningConfigRef;
  if (tuningConfigOptional.has_value() && !tuningConfigOptional->empty()) {
    tuningConfigRef = at::IntArrayRef(*tuningConfigOptional);
  }

#ifdef AFD_ASCEND_950
  // ### PATCH START: Ascend 950 native MX dispatch.
  TORCH_CHECK(dequantMode == QUANT_MODE_MX && quantMode == QUANT_MODE_MX &&
                  allWeightAssistMatrix.empty() && swigluLimit == 0.0 &&
                  (groupListType == 0 || groupListType == 1),
              "Ascend 950 layered SwiGLU requires MX quantization and no assist matrix or clamp");
  const bool transpose_weight = check_layered_mx_inputs(
      x, allWeight, allWeightScale, xScale, groupList, layerIndex);
  at::Tensor yOut;
  at::Tensor yScaleOut;
  AllocSwigluQuantOutputs(x, allWeight[0], xScale, allWeightScale, quantMode, yOut, yScaleOut);
  const LayeredMxTensor mx_x{x}, mx_x_scale{xScale}, mx_groups{groupList}, mx_layer{layerIndex},
      mx_y{yOut}, mx_y_scale{yScaleOut};
  const LayeredMxTensorList mx_weight{allWeight}, mx_scale{allWeightScale};
  EXEC_NPU_CMD(aclnnAfdMxGmmSwiglu, mx_x, mx_weight, mx_scale, mx_x_scale, mx_groups, mx_layer,
               dequantMode, quantMode, groupListType, transpose_weight, tuningConfigRef, mx_y, mx_y_scale);
  return {yOut, yScaleOut};
  // ### PATCH END: Ascend 950 native MX dispatch.
#else
  // bias / smoothScale are not exposed: bias must stay null on the A8W4/A8W8
  // paths and smoothScale is A4W4-only; pass empty placeholders the op_api
  // normalizes to nullptr.
  at::Tensor biasPlaceholder;
  at::Tensor smoothScalePlaceholder;

  // EXEC_NPU_CMD's parameter packing requires lvalues; materialize the derived
  // attrs. The aclnn API has no quant_dtype argument -- the op_api derives it
  // from the output tensor's dtype via output->GetDataType().
  int64_t dequantDtype = ACL_FLOAT;
  at::Tensor yOut;
  at::Tensor yScaleOut;
  AllocSwigluQuantOutputs(x, allWeight[0], xScale, allWeightScale, quantMode, yOut, yScaleOut);
  EXEC_NPU_CMD(aclnnGroupedMatmulSwigluQuantV2Layered,
               x, allWeight, allWeightScale, allWeightAssistMatrix,
               biasPlaceholder, xScale, smoothScalePlaceholder, groupList,
               layerIndex, dequantMode, dequantDtype, quantMode, groupListType,
               tuningConfigRef, swigluLimit, yOut, yScaleOut);
  return {yOut, yScaleOut};
#endif
}

// Source: gmm_swiglu_quant_v2_layered.cpp::cam_gmm_swiglu_quant_v2_layered_impl_meta.
tensor_list impl_meta(
    const at::Tensor &x, const at::TensorList &allWeight,
    const at::TensorList &allWeightScale,
    const at::TensorList &allWeightAssistMatrix, const at::Tensor &xScale,
    const at::Tensor &groupList, const at::Tensor &layerIndex,
    const int64_t dequantMode, const int64_t quantMode,
    const int64_t groupListType,
    const c10::optional<std::vector<int64_t>> &tuningConfigOptional,
    const double swigluLimit) {
  // Meta dispatch never reaches the op_api, so the binding is the only layer
  // that can enforce the layered list contract on this path.
  check_lists(allWeight, allWeightScale, allWeightAssistMatrix, layerIndex);
  check_swiglu_limit(swigluLimit, allWeight);
#ifdef AFD_ASCEND_950
  TORCH_CHECK(dequantMode == QUANT_MODE_MX && quantMode == QUANT_MODE_MX &&
                  allWeightAssistMatrix.empty() && swigluLimit == 0.0 &&
                  (groupListType == 0 || groupListType == 1),
              "Ascend 950 layered SwiGLU requires MX quantization and no assist matrix or clamp");
  check_layered_mx_inputs(x, allWeight, allWeightScale, xScale, groupList, layerIndex);
#endif
  at::Tensor yOut;
  at::Tensor yScaleOut;
  AllocSwigluQuantOutputs(x, allWeight[0], xScale, allWeightScale, quantMode, yOut, yScaleOut);
  return {yOut, yScaleOut};
}

// Source: gmm_swiglu_quant_v2_layered.cpp::cam_gmm_swiglu_quant_v2_layered_impl.
tensor_list impl_dispatch(
    const at::Tensor &x, const at::TensorList &allWeight,
    const at::TensorList &allWeightScale,
    const at::TensorList &allWeightAssistMatrix, const at::Tensor &xScale,
    const at::Tensor &groupList, const at::Tensor &layerIndex,
    const int64_t dequantMode, const int64_t quantMode,
    const int64_t groupListType,
    const c10::optional<std::vector<int64_t>> &tuningConfigOptional,
    const double swigluLimit) {
  static auto op = torch::Dispatcher::singleton()
                       .findSchemaOrThrow(
                           "afd_ascend::gmm_swiglu_quant_v2_layered", "")
                       .typed<decltype(impl_dispatch)>();
  return op.call(x, allWeight, allWeightScale, allWeightAssistMatrix, xScale,
                 groupList, layerIndex, dequantMode, quantMode, groupListType,
                 tuningConfigOptional, swigluLimit);
}

// Source: gmm_swiglu_quant_v2_layered.cpp::ExtCamGmmSwigluQuantV2Layered.
// forward/backward via torch::autograd::Function subclass. Backward is
// intentionally empty (gradients stop here): the operator is inference-only.
class ExtGmmSwigluQuantV2Layered
    : public torch::autograd::Function<ExtGmmSwigluQuantV2Layered> {
 public:
  static tensor_list forward(
      torch::autograd::AutogradContext *ctx, const at::Tensor &x,
      const at::TensorList &allWeight, const at::TensorList &allWeightScale,
      const at::TensorList &allWeightAssistMatrix, const at::Tensor &xScale,
      const at::Tensor &groupList, const at::Tensor &layerIndex,
      const int64_t dequantMode, const int64_t quantMode,
      const int64_t groupListType,
      const c10::optional<std::vector<int64_t>> &tuningConfigOptional,
      const double swigluLimit) {
    at::AutoDispatchBelowADInplaceOrView guard;

    auto result = impl_dispatch(x, allWeight, allWeightScale,
                                allWeightAssistMatrix, xScale, groupList,
                                layerIndex, dequantMode, quantMode,
                                groupListType, tuningConfigOptional, swigluLimit);
    return result;
  }

  static tensor_list backward(torch::autograd::AutogradContext *ctx,
                              tensor_list grad_outputs) {
    return {at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(),
            at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(),
            at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

// Source: gmm_swiglu_quant_v2_layered.cpp::cam_gmm_swiglu_quant_v2_layered_impl_autograd.
tensor_list impl_autograd(
    const at::Tensor &x, const at::TensorList &allWeight,
    const at::TensorList &allWeightScale,
    const at::TensorList &allWeightAssistMatrix, const at::Tensor &xScale,
    const at::Tensor &groupList, const at::Tensor &layerIndex,
    const int64_t dequantMode, const int64_t quantMode,
    const int64_t groupListType,
    const c10::optional<std::vector<int64_t>> &tuningConfigOptional,
    const double swigluLimit) {
  auto result = ExtGmmSwigluQuantV2Layered::apply(
      x, allWeight, allWeightScale, allWeightAssistMatrix, xScale, groupList,
      layerIndex, dequantMode, quantMode, groupListType, tuningConfigOptional,
      swigluLimit);
  return result;
}

}  // namespace
}  // namespace afd_plugin::gmm_swiglu_quant

TORCH_LIBRARY_FRAGMENT(afd_ascend, ops) {
  ops.def("gmm_swiglu_quant_v2_layered(Tensor x, Tensor[] all_weight, "
          "Tensor[] all_weight_scale, Tensor[] all_weight_assist_matrix, "
          "Tensor x_scale, Tensor group_list, Tensor layer_index, "
          "int dequant_mode=0, int quant_mode=0, int group_list_type=0, "
          "int[]? tuning_config=None, float swiglu_limit=0.0) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(afd_ascend, PrivateUse1, ops) {
  ops.impl("gmm_swiglu_quant_v2_layered",
           &afd_plugin::gmm_swiglu_quant::impl_npu);
}

TORCH_LIBRARY_IMPL(afd_ascend, AutogradPrivateUse1, ops) {
  ops.impl("gmm_swiglu_quant_v2_layered",
           &afd_plugin::gmm_swiglu_quant::impl_autograd);
}

TORCH_LIBRARY_IMPL(afd_ascend, Meta, ops) {
  ops.impl("gmm_swiglu_quant_v2_layered",
           &afd_plugin::gmm_swiglu_quant::impl_meta);
}
