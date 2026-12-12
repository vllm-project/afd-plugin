// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include <ATen/ATen.h>

#include "pytorch_extension/op_api_common.h"

namespace afd_plugin {

inline at::Tensor layered_group_counts(const at::Tensor &group_list, int64_t group_list_type) {
  if (group_list_type == 1) {
    return group_list;
  }
  const auto preceding = at::cat(
      {at::zeros({1}, group_list.options()),
       group_list.slice(0, 0, group_list.size(0) - 1)});
  return group_list - preceding;
}

#ifdef AFD_ASCEND_950
inline bool check_layered_mx_inputs(const at::Tensor &x, const at::TensorList &weight,
                                    const at::TensorList &scale, const at::Tensor &x_scale,
                                    const at::Tensor &group_list, const at::Tensor &layer_index) {
  constexpr auto e4m3 = at::ScalarType::Float8_e4m3fn;
  constexpr auto e5m2 = at::ScalarType::Float8_e5m2;
  constexpr auto e2m1 = at::ScalarType::Float4_e2m1fn_x2;
  constexpr auto e8m0 = at::ScalarType::Float8_e8m0fnu;
  constexpr int64_t mx_scale_pair_width = 64;
  const auto activation_type = x.scalar_type();
  const auto weight_type = weight[0].scalar_type();
  const bool mixed = activation_type == e4m3 && weight_type == e2m1;
  const bool full_quant = activation_type == weight_type &&
                          (activation_type == e4m3 || activation_type == e5m2 || activation_type == e2m1);
  TORCH_CHECK(mixed || full_quant, "Ascend 950 layered GMM supports MXA8W4, MXFP4 and MXFP8");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && x.size(1) > 0,
              "MX activation must be contiguous [M, K]");
  TORCH_CHECK(weight[0].dim() == 3, "MX weight must be a three-dimensional expert tensor");
  const int64_t k = x.size(1) * (activation_type == e2m1 ? 2 : 1);
  const int64_t weight_values_per_byte = weight_type == e2m1 ? 2 : 1;
  const int64_t n = mixed ? weight[0].size(1) : weight[0].size(2) * weight_values_per_byte;
  TORCH_CHECK(n > 0 && (mixed ? weight[0].size(2) * weight_values_per_byte == k : weight[0].size(1) == k),
              "MX weight must use [E, K, N] for MXFP4/MXFP8 or [E, N, K] NZ for MXA8W4");
  TORCH_CHECK(group_list.device() == x.device() && layer_index.device() == x.device() &&
                  group_list.scalar_type() == at::kLong && group_list.dim() == 1 &&
                  group_list.numel() > 0 && group_list.is_contiguous() &&
                  layer_index.sizes() == at::IntArrayRef{1},
              "MX group_list and layer_index must be contiguous int64 tensors on the activation device");
  const int64_t scale_pairs = (k + mx_scale_pair_width - 1) / mx_scale_pair_width;
  TORCH_CHECK(x_scale.device() == x.device() && x_scale.is_contiguous() &&
                  x_scale.scalar_type() == e8m0 && x_scale.sizes() == at::IntArrayRef({x.size(0), scale_pairs, 2}),
              "MX activation scales must be contiguous E8M0 [M, ceil(K/64), 2]");
  const int64_t experts = group_list.numel();
  const int64_t scale_shape[] = {experts, mixed ? n : scale_pairs, mixed ? scale_pairs : n, 2};
  for (size_t layer = 0; layer < weight.size(); ++layer) {
    TORCH_CHECK(weight[layer].device() == x.device() && weight[layer].is_contiguous() &&
                    weight[layer].size(0) == experts && weight[layer].scalar_type() == weight_type &&
                    weight[layer].sizes() == weight[0].sizes(),
                "MX weights must have matching device, shape and dtype across layers");
    TORCH_CHECK(scale[layer].device() == x.device() && scale[layer].is_contiguous() &&
                    scale[layer].scalar_type() == e8m0 && scale[layer].sizes() == at::IntArrayRef(scale_shape),
                "MX weight scales must be E8M0 [E, ceil(K/64), N, 2] or [E, N, ceil(K/64), 2] for MXA8W4");
    if (x.device().type() == c10::DeviceType::PrivateUse1) {
      auto format = vllm_ascend::NPUBridge::GetNpuStorageImpl(weight[layer])->npu_desc_.npu_format_;
      const bool weight_is_nz =
          format == ACL_FORMAT_FRACTAL_NZ || format == ACL_FORMAT_FRACTAL_NZ_C0_16 ||
          format == ACL_FORMAT_FRACTAL_NZ_C0_32;
      TORCH_CHECK(mixed ? weight_is_nz : IsOpInputBaseFormat(weight[layer]),
                  "MXA8W4 requires [E, N, K/2] NZ weights and MXFP4/MXFP8 require ND weights");
    }
  }
  return mixed;
}
#endif

}  // namespace afd_plugin
