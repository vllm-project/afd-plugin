/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Expose AsyncMega endpoints, ticket encoding and offline compilation to Python.
 * Create: 2026-12-22
 * Note: MIT covers this AsyncMega code. See the repository LICENSE.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include "async_attn_send.hpp"
#include "async_mega_ffn.hpp"
#include "async_attn_recv.hpp"

namespace deep_gemm::mega_moe::split {

static void register_apis(py::module_& m) {
    py::class_<PeerLinks>(m, "_AsyncLinks", py::module_local())
        .def(py::init([](const std::string& name, uint32_t rank, bool switched, bool mesh,
                         const std::vector<std::string>& p2, const std::vector<std::string>& p1) {
            return PeerLinks(name, rank, kWorld, kAttention, switched, mesh, p2, p1);
        }));
    py::class_<Endpoint>(m, "_AsyncEndpoint", py::module_local())
        .def(py::init<const PeerLinks&, float, uint32_t, uint32_t, bool>())
        .def("init_mesh", &Endpoint::init_mesh)
        .def("init_p1", &Endpoint::init_p1)
        .def("init_urma", &Endpoint::init_urma)
        .def("release_after_drain", [](Endpoint& ep) {
            auto& lease = ep.handle.registration;
            DJ_HOST_ASSERT(lease != nullptr);
            lease->release_after_drain();
            lease = nullptr;
        })
        .def("inputs", &Endpoint::inputs)
        .def("bind", &Endpoint::bind)
        .def("send", &async_attn_send::send)
        .def("set_early_reduce", &Endpoint::set_early_reduce)
        .def("set_send_bucket", &Endpoint::set_send_bucket)
        .def("set_merge_limit", &Endpoint::set_merge_limit)
        .def_readwrite("interleaved", &Endpoint::interleaved)
        .def("ffn", &async_mega_ffn::step, py::arg("serial"), py::arg("receipt"), py::arg("profile") = py::none())
        .def("recv", &async_attn_recv::recv);
    m.attr("_async_dims") = py::make_tuple(kAttention, kOwners, kSlots, kCapacity, kLayers,
                                           kHidden, kTopK, kLocal, kBytes, kTicketWords);
    m.attr("_async_profile_words") = kProfileWords;
    m.attr("_async_send_bucket_min_tokens") = kSendBucketMinTokens;
    m.attr("_async_max_mbt") = kMaxMbt;
    m.attr("_async_merge_capacity") = kMergeCapacity;
    m.attr("_async_return_on_idle") = kReturnOnIdle;
    m.attr("_async_workspace_bytes") = py::make_tuple(kABytes, kFBytes<1>, kFBytes<2>, kFBytes<4>);
    m.def("_async_ticket", &ticket);
    m.def("_precompile_async", [](const std::string& version, const std::string& root, int arch, uint32_t width,
                                   bool dispatch, bool combine, bool profile, bool mesh_urma,
                                   bool bucket, bool mesh_write, bool early_reduce) {
        DJ_HOST_ASSERT(arch > 0 && valid_width(width));
        auto compiler = make_jit(version, root, arch);
        py::dict entries;
        for (const auto& [name, code] : {
                std::pair{"async_attn_send", async_attn_send_source(width, bucket)},
                std::pair{"async_mega_ffn", async_mega_ffn_source(width, dispatch, combine, profile, mesh_urma,
                                                                   mesh_write, early_reduce)},
                std::pair{"async_attn_recv", async_attn_recv_source(width, early_reduce)}}) {
            try {
                entries[name] = compiler->compile_without_load(name, code).string();
            } catch (const std::exception& e) {
                entries[name] = py::none();
                std::fprintf(stderr, "COMPILE_FAILED %s %s\n", name, e.what());
            }
        }
        for (const auto& entry : entries)
            DJ_HOST_ASSERT(!entry.second.is_none(), "One or more split kernels failed, see COMPILE_FAILED");
        return entries;
    });
}

} // namespace deep_gemm::mega_moe::split
