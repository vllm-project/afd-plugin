// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include <ATen/ATen.h>
#include <limits>

namespace afd_plugin {

// The CANN A2E kernel copies the activation region with MTE and never
// performs arithmetic on it. Use its existing 16-bit lanes to transport two
// contiguous byte planes, [all E4M3 values][all E8M0 scales][tail padding].
// Keep the ACLNN ABI and the routing channels unchanged. Both the Meta and
// PrivateUse1 registrations use this adapter around their original A2E op.
template <auto Transport>
std::vector<at::Tensor> a2e_with_mxfp8(
    const at::Tensor &x,
    const c10::optional<at::Tensor> &expert_ids,
    const c10::optional<at::Tensor> &scales,
    int64_t batch_size, int64_t hidden_size, int64_t topk,
    int64_t expert_rank_size, int64_t attention_rank_size, int64_t rank,
    c10::string_view group_ep, int64_t aiv_num, int64_t compute_gate,
    const c10::optional<at::Tensor> &x_scale, int64_t quant_mode) {
  constexpr int64_t kMxFp8 = 4;
  constexpr int64_t kGroupSize = 32;
  constexpr int64_t kMaxRoleRanks = 32;
  constexpr int64_t kRoutingBytes = (192 - 1) * 1024;  // recvExpertIdsWithMte UB
  constexpr int64_t kMinRoutingCores = 3;  // IDs, weights and at least one payload core
  constexpr int64_t kMaxOffset = std::numeric_limits<int32_t>::max();
  constexpr int64_t kLaneBytes = sizeof(at::BFloat16);
  constexpr auto kActivation = at::ScalarType::Float8_e4m3fn;
  constexpr auto kScale = at::ScalarType::Float8_e8m0fnu;

  if (quant_mode == 0) {
    TORCH_CHECK(!x_scale && x.scalar_type() != kActivation,
                "A2E E4M3 input and x_scale require quant_mode=4");
    return Transport(x, expert_ids, scales, batch_size, hidden_size, topk,
                     expert_rank_size, attention_rank_size, rank, group_ep,
                     aiv_num, compute_gate);
  }
  TORCH_CHECK(quant_mode == kMxFp8, "A2E quant_mode must be 0 or 4");
  TORCH_CHECK(expert_rank_size > 0 && expert_rank_size <= kMaxRoleRanks &&
                  attention_rank_size == expert_rank_size &&
                  rank >= 0 && rank < expert_rank_size + attention_rank_size,
              "A2E MXFP8 requires paired Attention and FFN ranks");
  TORCH_CHECK(compute_gate == 1 && aiv_num >= kMinRoutingCores && aiv_num <= kMaxOffset,
              "A2E MXFP8 requires Attention routing and at least 3 AIV cores");
  TORCH_CHECK(batch_size > 0 && topk > 0 &&
                  batch_size <= kRoutingBytes / sizeof(int32_t) / topk,
              "A2E MXFP8 routing IDs must fit the receive buffer");
  TORCH_CHECK(hidden_size > 0 && hidden_size <= kMaxOffset,
              "A2E MXFP8 hidden_size must be a positive int32");
  const int64_t groups = (hidden_size + kGroupSize - 1) / kGroupSize;
  const int64_t lanes = (hidden_size + groups + kLaneBytes - 1) / kLaneBytes;
  const int64_t routing_bytes = batch_size * topk * (sizeof(int32_t) + sizeof(float));
  TORCH_CHECK(batch_size * lanes * kLaneBytes + routing_bytes + sizeof(int32_t) <= kMaxOffset,
              "A2E MXFP8 packet exceeds int32 addressing");

  const bool sending = rank >= expert_rank_size;
  const auto matches = [&](const at::Tensor &t, int64_t rows, int64_t cols,
                           at::ScalarType dtype) {
    return t.scalar_type() == dtype && t.device() == x.device() &&
           t.is_contiguous() && t.sizes() == at::IntArrayRef({rows, cols});
  };
  TORCH_CHECK(matches(x, sending ? batch_size : 0, hidden_size, kActivation),
              "A2E MXFP8 requires contiguous E4M3 input (zero rows on FFN)");
  at::Tensor payload;
  if (sending) {
    TORCH_CHECK(x_scale && matches(*x_scale, batch_size, groups, kScale),
                "A2E MXFP8 requires contiguous E8M0 x_scale [tokens, ceil(hidden/32)]");
    TORCH_CHECK(expert_ids && matches(*expert_ids, batch_size, topk, at::kInt) &&
                    scales && matches(*scales, batch_size, topk, at::kFloat),
                "A2E MXFP8 requires int32 IDs and float32 weights [tokens, topk]");
    std::vector<at::Tensor> planes{x.view(at::kByte).flatten(),
                                    x_scale->view(at::kByte).flatten()};
    const int64_t pad = lanes * kLaneBytes - hidden_size - groups;
    if (pad != 0) {
      planes.push_back(at::zeros({batch_size * pad}, x.options().dtype(at::kByte)));
    }
    payload = at::cat(planes).view(at::kBFloat16).view({batch_size, lanes});
  } else {
    TORCH_CHECK(!x_scale, "FFN receives x_scale from Attention");
    payload = at::empty({0, lanes}, x.options().dtype(at::kBFloat16));
  }

  auto outputs = Transport(payload, expert_ids, scales, batch_size, lanes, topk,
                           expert_rank_size, attention_rank_size, rank, group_ep,
                           aiv_num, compute_gate);
  if (sending) {
    outputs[0] = at::empty({1, 1}, x.options());
    outputs.push_back(at::empty({1, 1}, x_scale->options()));
  } else {
    // The two views are contiguous and disjoint. No unpack kernel or
    // floating-point conversion is needed on the FFN side.
    auto bytes = outputs[0].view(at::kByte).flatten();
    const int64_t values = batch_size * hidden_size;
    outputs[0] = bytes.narrow(0, 0, values).view(kActivation).view({batch_size, hidden_size});
    outputs.push_back(bytes.narrow(0, values, batch_size * groups)
                          .view(kScale).view({batch_size, groups}));
  }
  return outputs;
}

}  // namespace afd_plugin
