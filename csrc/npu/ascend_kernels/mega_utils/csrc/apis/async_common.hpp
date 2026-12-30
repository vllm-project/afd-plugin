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
#include <fmt/format.h>

namespace deep_gemm::mega_moe::split {

using Pair = std::tuple<torch::Tensor, torch::Tensor>;
using Layer = std::tuple<Pair, Pair>;

static void validate_send_bucket(const Geometry& shape) {
    const auto routes = uint64_t{kCapacity} * shape.topk;
    const auto bytes = shape.bucket_words() * sizeof(uint32_t);
    if (routes > kBucketOrdinalMask || bytes > UBSizeBytes)
        throw py::value_error(fmt::format(
            "AFD_DG_SEND_BUCKET=1 supports at most {} routes per slot and {} UB bytes per AIV. "
            "The compiled layout needs {} routes per slot and {} UB bytes per AIV. "
            "Reduce AFD_MAX_MBT or set AFD_DG_SEND_BUCKET=0.",
            kBucketOrdinalMask, UBSizeBytes, routes, bytes));
}

struct Endpoint {
    const uint32_t rank, width;
    const Geometry shape;
    const layout::Workspace attention;
    PeerLinks links;
    SymmBuffer handle;
    // Own the tensors behind every pointer until the endpoint has drained.
    std::vector<Layer> layers;
    torch::Tensor pointers;
    const float clamp;
    uint32_t merge_limit = 1;
    bool interleaved = false;
    bool send_bucket = false;
    bool early_reduce = false;
    void* channels = nullptr;
    void* p1_channels = nullptr;
    uint32_t mesh_aivs = 0, p1_aivs = 0;
    uint32_t p1_readers = 0, mesh_writers = 0;
    bool urma_dispatch = false;
    bool urma_combine = false;

    void init_urma(const UrmaChannels::ExchangePorts& exchange_ports, bool dispatch, bool combine) {
        DJ_HOST_ASSERT(handle.registration && channels == nullptr && layers.empty() && (dispatch || combine));
        // The channel table starts with one mapping per peer. Use independent
        // SQ/CQ pairs for each active direction, with one writer per AIV1.
        handle.registration->init_urma(kNumAICores * (dispatch + combine), exchange_ports, links.p2);
        channels = handle.registration->urma->device_channels;
        DJ_HOST_ASSERT(channels != nullptr);
        urma_dispatch = dispatch;
        urma_combine = combine;
    }

    void init_mesh(const std::function<std::vector<uint16_t>(uint32_t, uint16_t)>& exchange,
                   uint32_t readers, uint32_t writers) {
        DJ_HOST_ASSERT(handle.registration && layers.empty() && writers <= kNumAICores && (!writers || urma_combine));
        DJ_HOST_ASSERT(!readers || (readers == mesh_aivs && (urma_dispatch || readers == kNumAICores)));
        if (readers)
            urma_dispatch = true;
        handle.registration->init_mesh_channels(links.mesh, kAttention, readers, writers, exchange);
        mesh_writers = writers;
    }

    void init_p1(const UrmaChannels::ExchangePorts& exchange_ports,
                 uint32_t writers, uint32_t readers) {
        DJ_HOST_ASSERT(handle.registration && channels && !p1_channels && layers.empty() && (writers || readers));
        DJ_HOST_ASSERT(!writers || (urma_combine && writers <= kNumAICores - mesh_writers));
        DJ_HOST_ASSERT(!readers || (urma_dispatch && readers <= kNumAICores - mesh_aivs));
        // Use the same core offsets as P2. With Combine enabled, reads start at 32.
        handle.registration->init_urma(kNumAICores * (urma_combine + (readers != 0)), exchange_ports, links.p1, true);
        p1_channels = handle.registration->urma_p1->device_channels;
        DJ_HOST_ASSERT(p1_channels);
        p1_aivs = writers;
        p1_readers = readers;
    }

    void set_early_reduce(bool enabled) {
        DJ_HOST_ASSERT(layers.empty());
        early_reduce = enabled;
    }

    void set_send_bucket(bool enabled) {
        DJ_HOST_ASSERT(layers.empty());
        if (enabled)
            validate_send_bucket(shape);
        send_bucket = enabled;
    }

    void set_merge_limit(uint32_t limit) {
        DJ_HOST_ASSERT(rank >= kAttention && width == 1 && limit >= 1 && limit <= kMergeCapacity);
        merge_limit = limit;
    }

    Endpoint(const PeerLinks& plan, float clamp, uint32_t width, uint32_t mesh_readers, bool paired_mte, Geometry geometry):
        rank(plan.rank), width(width), shape(geometry), attention(shape.attention()),
        links(plan), handle(plan, shape.bytes(), paired_mte ? kAttention : 0),
        clamp(static_cast<float>(c10::BFloat16(clamp))), mesh_aivs(mesh_readers) {
        DJ_HOST_ASSERT(mesh_readers <= kNumAICores);
        if (paired_mte)
            handle.registration->init_mte_reads();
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
        const uint32_t experts = rank < kAttention ? 0 : shape.local();
        const auto l1 = check_weights(first, 2 * shape.intermediate / layout::BLOCK_N, shape.hidden, experts);
        const auto l2 = check_weights(second, shape.hidden / layout::BLOCK_N, shape.intermediate, experts);
        if (rank < kAttention)
            return {{}, {}, l1, l2};
        return {l1, l2, {}, {}};
    }

    void bind(const std::vector<Layer>& packed) {
        DJ_HOST_ASSERT(layers.empty() && !packed.empty() && packed.size() <= kMaxLayers);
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
        const auto offset = kStart + slot * attention.num_aligned_bytes;
        return std::make_tuple(
            slice_buffer(buf, offset + attention.input.acts.data.offset, {kCapacity, shape.hidden}, torch::kFloat8_e4m3fn),
            slice_buffer(buf, offset + attention.input.acts.sf.offset, {kCapacity, attention.config.num_input_sf_pairs}, torch::kInt16),
            slice_buffer(buf, offset + attention.input.topk_idx.offset, {kCapacity, shape.topk}, torch::kInt64),
            slice_buffer(buf, offset + attention.input.topk_weights.offset, {kCapacity, shape.topk}, torch::kFloat32));
    }

    void check_ticket(uint32_t slot, uint64_t tag) const {
        DJ_HOST_ASSERT(rank < kAttention && slot < kSlots && generation(tag) > 0);
        DJ_HOST_ASSERT(layer(tag) < layers.size() && rows(tag) <= kCapacity);
    }
};

} // namespace deep_gemm::mega_moe::split
