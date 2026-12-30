/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Manage the per-rank endpoint, shared buffers and layer weight bindings.
 * Create: 2026-12-22
 * Note: MIT covers this AsyncMega code. See the repository LICENSE.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include "buffer.hpp"
#include <deep_gemm/layout/async_mega.hpp>

namespace deep_gemm::mega_moe::split {

using Pair = std::tuple<torch::Tensor, torch::Tensor>;
using Layer = std::tuple<Pair, Pair>;

struct Endpoint {
    const uint32_t rank, width;
    SymmBuffer handle;
    // Own the tensors behind every pointer until the endpoint has drained.
    std::vector<Layer> layers;
    torch::Tensor pointers;
    const float clamp;
    uint32_t merge_limit = 1;
    bool interleaved = false;
    void* combine_channels = nullptr;

    void init_urma(const UrmaChannels::ExchangePorts& exchange_ports) {
        DJ_HOST_ASSERT(handle.registration && combine_channels == nullptr && layers.empty());
        // Each AIV1 owns one send queue. All ranks also expose a registered peer buffer.
        handle.registration->init_urma(kNumAICores, exchange_ports);
        combine_channels = handle.registration->urma->device_channels;
        DJ_HOST_ASSERT(combine_channels != nullptr);
    }

    void set_merge_limit(uint32_t limit) {
        DJ_HOST_ASSERT(rank >= kAttention && width == 1 && limit >= 1 && limit <= kMergeCapacity);
        merge_limit = limit;
    }

    Endpoint(uint32_t rank, const std::string& name, float clamp, uint32_t width):
        rank(rank), width(width), handle(rank, kWorld, name, kBytes), clamp(static_cast<float>(c10::BFloat16(clamp))) {
        DJ_HOST_ASSERT(valid_width(width));
        DJ_HOST_ASSERT(std::isfinite(clamp) && clamp >= 0);
    }

    layout::SymBuffer address() const {
        DJ_HOST_ASSERT(handle.registration != nullptr);
        int32_t device;
        DJ_ACL_CHECK(aclrtGetDevice(&device));
        DJ_HOST_ASSERT(device == handle.buffer.get_device());
        return {handle.buffer_ptrs[rank], rank, handle.buffer_offsets.data_ptr<int64_t>()};
    }

    layout::Weights weights(const Layer& layer) const {
        const auto& [first, second] = layer;
        for (const auto* pair : {&first, &second}) {
            DJ_HOST_ASSERT(std::get<0>(*pair).device() == handle.buffer.device());
            DJ_HOST_ASSERT(std::get<1>(*pair).device() == handle.buffer.device());
        }
        const uint32_t experts = rank < kAttention ? 0 : kLocal;
        const auto l1 = check_weights(first, 2 * kIntermediate / layout::BLOCK_N, kHidden, experts);
        const auto l2 = check_weights(second, kHidden / layout::BLOCK_N, kIntermediate, experts);
        if (rank < kAttention)
            return {{}, {}, l1, l2};
        return {l1, l2, {}, {}};
    }

    void bind(const std::vector<Layer>& packed) {
        DJ_HOST_ASSERT(layers.empty() && !packed.empty() && packed.size() <= kLayers);
        std::vector<int64_t> addresses;
        for (const auto& layer : packed) {
            const auto w = weights(layer);
            if (rank >= kAttention) {
                for (auto matrix : {w.l1, w.l2}) {
                    addresses.push_back(reinterpret_cast<int64_t>(matrix.data));
                    addresses.push_back(reinterpret_cast<int64_t>(matrix.sf));
                }
            }
        }
        if (rank >= kAttention)
            pointers = torch::tensor(addresses, torch::TensorOptions().dtype(torch::kInt64)).to(handle.buffer.device());
        layers = packed;
    }

    auto inputs(uint32_t slot) const {
        DJ_HOST_ASSERT(rank < kAttention && slot < kSlots);
        const auto& buf = handle.buffer;
        const auto offset = slot_offset(slot);
        return std::make_tuple(
            slice_buffer(buf, offset + kA.input.acts.data.offset, {kCapacity, kHidden}, torch::kFloat8_e4m3fn),
            slice_buffer(buf, offset + kA.input.acts.sf.offset, {kCapacity, kA.config.num_input_sf_pairs}, torch::kInt16),
            slice_buffer(buf, offset + kA.input.topk_idx.offset, {kCapacity, kTopK}, torch::kInt64),
            slice_buffer(buf, offset + kA.input.topk_weights.offset, {kCapacity, kTopK}, torch::kFloat32));
    }

    void check_ticket(uint32_t slot, uint64_t tag) const {
        DJ_HOST_ASSERT(rank < kAttention && slot < kSlots && generation(tag) > 0);
        DJ_HOST_ASSERT(layer(tag) < layers.size() && rows(tag) <= kCapacity);
    }
};

} // namespace deep_gemm::mega_moe::split
