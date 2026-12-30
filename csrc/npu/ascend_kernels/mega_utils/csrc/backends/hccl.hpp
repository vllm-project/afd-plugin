/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Register HCCL peer memory and pass the port exchange callback to URMA.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>

#include <deep_gemm/common.hpp>
#include <deep_jit/backend/ascend/driver.hpp>
#include "urma.hpp"

#define DG_HCCL_CHECK(cmd) \
do { \
    const auto result = (cmd); \
    DJ_HOST_ASSERT(result == HCCL_SUCCESS, "{} failed: {} ({})", \
                   #cmd, static_cast<int>(result), HcclGetErrorString(result)); \
} while (0)

namespace deep_gemm {

// Resolve the local rank graph once. No registration or peer exchange may
// start until every rank has successfully selected all required links.
struct PeerLinks {
    std::string name;
    HcclComm comm = nullptr;
    uint32_t rank, world;
    std::vector<HcclChannelDesc> ub;
    std::vector<CommLink> p2, p1, mesh;

    PeerLinks(const std::string& group, uint32_t rank, uint32_t world, uint32_t attention,
              bool switched, bool direct, const std::vector<std::string>& p2_eids,
              const std::vector<std::string>& p1_eids):
        name(group), rank(rank), world(world) {
        DJ_HOST_ASSERT(rank < world && attention * 2 == world);
        DG_HCCL_CHECK(HcclCommGetHandleWithName(name.c_str(), &comm));
        uint32_t* layers = nullptr;
        uint32_t count = 0;
        DG_HCCL_CHECK(HcclRankGraphGetLayers(comm, &layers, &count));
        DJ_HOST_ASSERT(count >= 2, "UBMEM requires network layer 1");
        if (direct)
            mesh.resize(world);
        for (uint32_t peer = 0; peer < world; ++peer) {
            if (peer == rank)
                continue;
            ub.push_back(make_peer_descriptor(comm, layers[1], rank, peer));
            if (switched)
                p2.push_back(select_ctp(layers[1], peer, false, p2_eids));
            if (!p1_eids.empty())
                p1.push_back(select_ctp(layers[1], peer, false, p1_eids));
            if (direct && (rank < attention) != (peer < attention))
                mesh[peer] = select_ctp(layers[0], peer, true, {});
        }
        // A switched queue bank shares one local endpoint across peers.
        for (const auto* bank : {&p2, &p1}) {
            if (!bank->empty())
                UrmaChannels::validate_local_endpoint(*bank);
        }
    }

private:
    CommLink select_ctp(uint32_t layer, uint32_t peer, bool direct,
                        const std::vector<std::string>& eids) const {
        const auto matches = [&](const EndpointDesc& ep) {
            const auto& addr = ep.commAddr;
            if (addr.type != COMM_ADDR_TYPE_EID && addr.type != COMM_ADDR_TYPE_IP_V6)
                return false;
            const std::string eid(reinterpret_cast<const char*>(addr.eid), 16);
            return std::find(eids.begin(), eids.end(), eid) != eids.end();
        };
        CommLink* links = nullptr;
        uint32_t n = 0, found = 0;
        DG_HCCL_CHECK(HcclRankGraphGetLinks(comm, layer, rank, peer, &links, &n));
        CommLink selected{};
        for (uint32_t i = 0; i < n; ++i) {
            const auto& link = links[i];
            if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP)
                continue;
            // Preserve the original single-plane policy when no EIDs were requested.
            if (!direct && eids.empty())
                return link;
            if (direct ? link.linkAttr.hop == 1 :
                link.linkAttr.hop > 1 && matches(link.srcEndpointDesc) && matches(link.dstEndpointDesc)) {
                selected = link;
                ++found;
            }
        }
        DJ_HOST_ASSERT(found == 1, "Expected one CTP link on layer {} from rank {} to {}, got {}",
                       layer, rank, peer, found);
        return selected;
    }

    static HcclChannelDesc make_peer_descriptor(
        HcclComm comm,
        uint32_t layer,
        uint32_t rank_idx,
        uint32_t peer_rank_idx) {
        CommLink* links = nullptr;
        uint32_t num_links = 0;
        DG_HCCL_CHECK(HcclRankGraphGetLinks(
            comm, layer, rank_idx, peer_rank_idx, &links, &num_links));

        for (uint32_t link_idx = 0; link_idx < num_links; ++link_idx) {
            const auto& link = links[link_idx];
            if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM)
                continue;

            HcclChannelDesc descriptor;
            DG_HCCL_CHECK(HcclChannelDescInit(&descriptor, 1));
            descriptor.remoteRank = peer_rank_idx;
            descriptor.channelProtocol = link.linkAttr.linkProtocol;
            descriptor.localEndpoint.protocol = link.srcEndpointDesc.protocol;
            descriptor.localEndpoint.commAddr = link.srcEndpointDesc.commAddr;
            descriptor.localEndpoint.loc = link.srcEndpointDesc.loc;
            descriptor.remoteEndpoint.protocol = link.dstEndpointDesc.protocol;
            descriptor.remoteEndpoint.commAddr = link.dstEndpointDesc.commAddr;
            descriptor.remoteEndpoint.loc = link.dstEndpointDesc.loc;
            descriptor.notifyNum = 3;
            descriptor.memHandleNum = 1;
            return descriptor;
        }

        DJ_HOST_ASSERT(false, "No UBMEM link from rank {} to peer {} on layer {} ({} links)",
                       rank_idx, peer_rank_idx, layer, num_links);
        return {};
    }
};

// Leases one process-lifetime HCCL-registered segment and resolves every peer's UBMEM VA
class HCCLSymmetricBuffer {
public:
    void* buffer = nullptr;
    std::vector<uint64_t> peer_ptrs;
    std::unique_ptr<UrmaChannels> urma;
    std::unique_ptr<UrmaChannels> urma_p1;
    // Each direct edge has its own local EID and remote registration.
    std::vector<std::unique_ptr<UrmaChannels>> mesh_channels;
    void* dispatch_routes = nullptr;
    void* combine_routes = nullptr;

private:
    std::string group_name;
    HcclComm comm = nullptr;
    HcclMemHandle memory_handle{};
    uint32_t rank_idx;
    uint32_t num_ranks;
    uint64_t num_bytes;
    bool leased = false;
    uint32_t paired_attention;
    std::vector<uint64_t> alternate;
    std::string memory_tag;

    struct Pool {
        std::mutex mutex;
        std::vector<HCCLSymmetricBuffer*> buffers;
    };

public:
    void init_urma(uint32_t num_jetties, const UrmaChannels::ExchangePorts& exchange_ports,
                   const std::vector<CommLink>& links, bool secondary = false) {
        auto& bank = secondary ? urma_p1 : urma;
        if (bank != nullptr)
            return;
        DJ_HOST_ASSERT(!secondary || urma);
        bank = std::make_unique<UrmaChannels>(buffer, num_bytes, rank_idx, num_ranks, num_jetties,
                                               secondary ? memory_tag + "_p1" : memory_tag, exchange_ports, links);
    }

    void init_mesh_channels(const std::vector<CommLink>& mesh, uint32_t attention, uint32_t readers, uint32_t writers,
                            const std::function<std::vector<uint16_t>(uint32_t, uint16_t)>& exchange) {
        DJ_HOST_ASSERT(mesh_channels.empty() && attention * 2 == num_ranks && readers + writers > 0);
        DJ_HOST_ASSERT(mesh.size() == num_ranks);
        std::vector<uint64_t> routes(attention), writes(attention);
        const uint32_t local = rank_idx < attention ? 0 : 1;
        // A_i pairs with F_(i+r) in round r. All ranks enter one port
        // exchange per round, including when using the union TCPStore.
        for (uint32_t r = 0; r < attention; ++r) {
            const uint32_t a = local ? (rank_idx - r) % attention : rank_idx;
            const uint32_t f = attention + (a + r) % attention;
            const uint32_t peer = local ? a : f;
            const std::vector<CommLink> pair{mesh[peer]};
            auto ports = [&](uint16_t port) {
                const auto all = exchange(r, port);
                DJ_HOST_ASSERT(all.size() == num_ranks);
                return std::vector<uint16_t>{all[a], all[f]};
            };
            const auto tag = memory_tag + "_mesh_" + std::to_string(a) + "_" + std::to_string(f);
            mesh_channels.push_back(std::make_unique<UrmaChannels>(
                buffer, num_bytes, local, 2, readers + writers, tag, ports, pair));
            if (local) {
                // Each two-rank table contains only this A-F pair. Keep separate SQ/CQs
                // for READ and WRITE, including when both use the same AIV1.
                routes[a] = reinterpret_cast<uint64_t>(mesh_channels.back()->device_channels);
                writes[a] = routes[a] + readers * sizeof(uint64_t);
            }
        }
        if (local && readers)
            upload_routes(routes, dispatch_routes);
        if (local && writers)
            upload_routes(writes, combine_routes);
    }

    // The pooled registration owns both aliases. Each F lease gets its own
    // device table, including the explicit zero and all-primary controls.
    void init_mte_reads() {
        DJ_HOST_ASSERT(paired_attention);
        if (rank_idx < paired_attention)
            return;
        std::vector<uint64_t> routes(peer_ptrs.begin(), peer_ptrs.begin() + paired_attention);
        routes.insert(routes.end(), alternate.begin(), alternate.begin() + paired_attention);
        upload_routes(routes, dispatch_routes);
    }

    static HCCLSymmetricBuffer* acquire(const PeerLinks& links, uint64_t num_bytes, uint32_t paired_attention) {
        DJ_HOST_ASSERT(num_bytes > 0);
        auto& pool = get_pool();
        std::lock_guard lock(pool.mutex);
        HCCLSymmetricBuffer* selected = nullptr;
        for (auto candidate : pool.buffers) {
            if (candidate->group_name != links.name || candidate->comm != links.comm)
                continue;
            DJ_HOST_ASSERT(candidate->paired_attention == paired_attention,
                           "Use a fresh communicator to change the UB_MEM registration policy");
            if (candidate->leased or
                candidate->rank_idx != links.rank or candidate->num_ranks != links.world or
                candidate->num_bytes < num_bytes)
                continue;
            if (selected == nullptr or candidate->num_bytes < selected->num_bytes)
                selected = candidate;
        }
        if (selected == nullptr) {
            selected = new HCCLSymmetricBuffer(links, num_bytes, paired_attention);
            pool.buffers.push_back(selected);
        } else {
            DJ_ACL_CHECK(aclrtMemset(selected->buffer, num_bytes, 0, num_bytes));
        }
        selected->leased = true;
        // The pool owns the allocation for the process lifetime. Failed or
        // abandoned drains leave it leased, including any live URMA queues.
        return selected;
    }

    void release_after_drain() {
        std::lock_guard lock(get_pool().mutex);
        DJ_HOST_ASSERT(leased);
        if (dispatch_routes)
            DJ_ACL_CHECK(aclrtFree(dispatch_routes));
        dispatch_routes = nullptr;
        if (combine_routes)
            DJ_ACL_CHECK(aclrtFree(combine_routes));
        combine_routes = nullptr;
        mesh_channels.clear();
        urma_p1.reset();
        urma.reset();
        leased = false;
    }

    HCCLSymmetricBuffer(const HCCLSymmetricBuffer&) = delete;
    HCCLSymmetricBuffer& operator=(const HCCLSymmetricBuffer&) = delete;

private:
    HCCLSymmetricBuffer(const PeerLinks& links, uint64_t num_bytes, uint32_t paired_attention):
        group_name(links.name), comm(links.comm), rank_idx(links.rank),
        num_ranks(links.world), num_bytes(num_bytes), paired_attention(paired_attention) {
        if (paired_attention) {
            DJ_HOST_ASSERT(num_ranks == 8 && paired_attention == 4);
            alternate.resize(num_ranks);
        }
        DJ_ACL_CHECK(aclrtMalloc(&buffer, num_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemset(buffer, num_bytes, 0, num_bytes));

        // NOTES: Ranks must match process-wide registration order, including subgroup allocations
        static std::atomic<uint32_t> next_tag_idx = 0;
        memory_tag = "deep_gemm_mega_moe_" + std::to_string(next_tag_idx.fetch_add(1));

        peer_ptrs = map_peers(links.ub);
    }

    static void upload_routes(const std::vector<uint64_t>& routes, void*& table) {
        DJ_HOST_ASSERT(!table);
        const size_t size = routes.size() * sizeof(uint64_t);
        DJ_ACL_CHECK(aclrtMalloc(&table, size, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemcpy(table, size, routes.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Control always uses the primary mapping. Paired MTE data can use either alias.
    std::vector<uint64_t> map_peers(const std::vector<HcclChannelDesc>& ub) {
        CommMem memory{};
        memory.type = COMM_MEM_TYPE_DEVICE;
        memory.addr = buffer;
        memory.size = num_bytes;
        DG_HCCL_CHECK(HcclCommMemReg(comm, memory_tag.c_str(), &memory, &memory_handle));
        std::vector<uint64_t> addresses(num_ranks);
        addresses[rank_idx] = reinterpret_cast<uint64_t>(buffer);

        std::vector<HcclChannelDesc> descriptors;
        descriptors.reserve(ub.size() + paired_attention);
        for (const auto& descriptor : ub) {
            const auto peer_rank_idx = descriptor.remoteRank;
            descriptors.push_back(descriptor);
            descriptors.back().memHandles = &memory_handle;
            if (paired_attention) {
                // Acquire both aliases together on the same layer-1 endpoints,
                // tag and window. A mirrors F's slots but only F uses multi-path.
                descriptors.back().ubMemAttr.pathMode = 1;
                if ((rank_idx < paired_attention) != (peer_rank_idx < paired_attention)) {
                    auto second = descriptors.back();
                    if (rank_idx >= paired_attention)
                        second.ubMemAttr.pathMode = 2;
                    descriptors.push_back(second);
                }
            }
        }

        std::vector<ChannelHandle> channels(descriptors.size(), 0);
        DG_HCCL_CHECK(HcclChannelAcquire(
            comm,
            CommEngine::COMM_ENGINE_AIV,
            descriptors.data(),
            static_cast<uint32_t>(descriptors.size()),
            channels.data()));

        for (uint32_t idx = 0; idx < descriptors.size(); ++idx) {
            uint32_t num_remote_memories = 0;
            CommMem* remote_memories = nullptr;
            char** memory_tags = nullptr;
            DG_HCCL_CHECK(HcclChannelGetRemoteMems(
                comm,
                channels[idx],
                &num_remote_memories,
                &remote_memories,
                &memory_tags));
            DJ_HOST_ASSERT(num_remote_memories > 0 and remote_memories != nullptr and memory_tags != nullptr);
            bool found = false;
            for (uint32_t memory_idx = 0; memory_idx < num_remote_memories; ++memory_idx) {
                if (memory_tags[memory_idx] == nullptr or memory_tag != memory_tags[memory_idx])
                    continue;
                DJ_HOST_ASSERT(remote_memories[memory_idx].size == num_bytes);
                const auto peer = descriptors[idx].remoteRank;
                const auto addr = reinterpret_cast<uint64_t>(remote_memories[memory_idx].addr);
                DJ_HOST_ASSERT(addr != 0);
                if (paired_attention && idx && descriptors[idx - 1].remoteRank == peer) {
                    DJ_HOST_ASSERT(channels[idx] != channels[idx - 1], "Duplicate MTE channel to peer {}", peer);
                    DJ_HOST_ASSERT(rank_idx < paired_attention || addr != addresses[peer],
                                   "Missing multi-path UB_MEM alias to peer {}", peer);
                    alternate[peer] = addr;
                } else {
                    addresses[peer] = addr;
                }
                found = true;
                break;
            }
            DJ_HOST_ASSERT(found);
        }
        return addresses;
    }

    // HcclCommMemReg has no matching HCCL unregister API. Keep registered allocations alive
    // for the process lifetime and reuse them; freeing one leaves stale remote mappings
    static Pool& get_pool() {
        static auto* pool = new Pool;
        return *pool;
    }
};

} // namespace deep_gemm
