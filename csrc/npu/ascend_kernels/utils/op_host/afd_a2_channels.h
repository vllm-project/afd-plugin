// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include "hccl/hccl.h"
#include "hccl/hccl_comm.h"
#include "hccl/hccl_channel.h"
#include "hccl/hccl_rank_graph.h"
#include "hccl/hccl_res.h"

namespace AfdA2 {
// The A2 MC2 KFC service accepts only one domain in a worker process.
// Use native HCCL AIV channels to resolve each group's own HCCS windows.
// The communicator owns both channels and memory. No staging or extra
// collective is needed in a layer, and graph replay uses the same table.
constexpr uint32_t kMaxRanks = 8;
struct Windows {
    std::once_flag init;
    std::array<uint64_t, kMaxRanks> addresses{};
    uint64_t capacity = 0;
    uint32_t rank = 0;
    uint32_t size = 0;
    bool valid = false;
};

#define AFD_HCCL_OK(call) do { \
    auto status = (call); \
    if (status != HCCL_SUCCESS) { \
        std::fprintf(stderr, "AFD 910B: %s failed (%d)\n", #call, int(status)); \
        return false; \
    } \
} while (false)

inline bool Acquire(HcclComm comm, const char *group, Windows &win)
{
    AFD_HCCL_OK(HcclGetRankId(comm, &win.rank));
    AFD_HCCL_OK(HcclGetRankSize(comm, &win.size));
    if (win.size < 2 || win.size > kMaxRanks || win.rank >= win.size) {
        return false;
    }
    std::array<HcclChannelDesc, kMaxRanks - 1> desc;
    std::array<ChannelHandle, kMaxRanks - 1> channels{};
    AFD_HCCL_OK(HcclChannelDescInit(desc.data(), win.size - 1));
    uint32_t *layers = nullptr;
    uint32_t numLayers = 0;
    AFD_HCCL_OK(HcclRankGraphGetLayers(comm, &layers, &numLayers));
    if (!layers || !numLayers) {
        return false;
    }
    for (uint32_t peer = 0; peer < win.size; ++peer) {
        if (peer == win.rank) {
            continue;
        }
        CommLink *links = nullptr;
        uint32_t count = 0;
        AFD_HCCL_OK(HcclRankGraphGetLinks(comm, layers[0], win.rank, peer, &links, &count));
        uint32_t i = 0;
        while (i < count && links[i].linkAttr.linkProtocol != COMM_PROTOCOL_HCCS) {
            ++i;
        }
        if (i == count) {
            std::fprintf(stderr, "AFD 910B: no HCCS link from %u to %u\n", win.rank, peer);
            return false;
        }
        auto &d = desc[peer - (peer > win.rank)];
        d.remoteRank = peer;
        d.channelProtocol = COMM_PROTOCOL_HCCS;
        d.localEndpoint = links[i].srcEndpointDesc;
        d.remoteEndpoint = links[i].dstEndpointDesc;
    }
    AFD_HCCL_OK(HcclChannelAcquire(comm, COMM_ENGINE_AIV, desc.data(), win.size - 1, channels.data()));
    void *local = nullptr;
    AFD_HCCL_OK(HcclGetHcclBuffer(comm, &local, &win.capacity));
    // Keep the beginning used for group negotiation outside CAM's flag region.
    constexpr uint64_t offset = 4ULL * 1024 * 1024;
    if (!local || win.capacity <= offset) {
        return false;
    }
    win.addresses[win.rank] = reinterpret_cast<uint64_t>(local) + offset;
    for (uint32_t peer = 0; peer < win.size; ++peer) {
        if (peer == win.rank) {
            continue;
        }
        uint64_t bytes = 0;
        void *ptr = nullptr;
        AFD_HCCL_OK(HcclChannelGetHcclBuffer(comm, channels[peer - (peer > win.rank)], &ptr, &bytes));
        if (!ptr || bytes < win.capacity) {
            return false;
        }
        win.addresses[peer] = reinterpret_cast<uint64_t>(ptr) + offset;
    }
    win.capacity -= offset;
    std::fprintf(stderr, "AFD 910B HCCS channels ready: group=%s rank=%u size=%u bytes=%lu\n",
                 group, win.rank, win.size, win.capacity);
    return true;
}

// Keep the same initialization between A2E and E2A and across tiling keys.
// Never hold the registry mutex while HCCL is connecting the peers.
inline bool FillWindows(const char *group, int rank, int size, uint64_t required,
                        uint64_t (&out)[kMaxRanks])
{
    if (!group || !*group) {
        return false;
    }
    HcclComm comm = nullptr;
    AFD_HCCL_OK(HcclCommGetHandleWithName(group, &comm));
    static std::mutex mutex;
    static std::unordered_map<std::string, std::shared_ptr<Windows>> cache;
    std::shared_ptr<Windows> win;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto &slot = cache[std::string(group) + "/" + std::to_string(reinterpret_cast<uintptr_t>(comm))];
        if (!slot) {
            slot = std::make_shared<Windows>();
        }
        win = slot;
    }
    std::call_once(win->init, [&] { win->valid = Acquire(comm, group, *win); });
    if (!win->valid || win->rank != static_cast<uint32_t>(rank) ||
        win->size != static_cast<uint32_t>(size) || required > win->capacity) {
        std::fprintf(stderr, "AFD 910B: invalid window group=%s rank=%d size=%d required=%lu capacity=%lu\n",
                     group, rank, size, required, win->capacity);
        return false;
    }
    std::copy(win->addresses.begin(), win->addresses.end(), out);
    return true;
}
#undef AFD_HCCL_OK
} // namespace AfdA2
