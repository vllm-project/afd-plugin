// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include <vector>

#include "afd_async_dispatch_send_arch35_v2/op_kernel/afd_native_dispatch_protocol.hpp"

namespace afd_plugin::cam_v2 {

inline constexpr int kOwnerQueueCount = deep_ep::afd::kAfdPeerTableOffset;
inline constexpr int kOwnerPeerTableOffset = deep_ep::afd::kAfdPeerTableOffset;

struct RoleChannel {
    int lane;
    int peer;
};

// One edge per (larger-side rank, lane). Its smaller-side endpoint is
// reused only for distinct peers. Both ends derive the same channel key
// (A rank, F rank, lane), including when the group widths do not divide.
inline std::vector<RoleChannel> role_channels(int local, int locals, int peers, bool attention)
{
    std::vector<RoleChannel> plan;
    for (int lane = 0; lane < kOwnerQueueCount; ++lane) {
        if (locals > peers || (locals == peers && attention)) {
            plan.push_back({lane, (local + lane) % peers});
        } else {
            const int start = (local + locals - lane % locals) % locals;
            for (int peer = start; peer < peers; peer += locals) {
                plan.push_back({lane, peer});
            }
        }
    }
    return plan;
}

// Geometry is validated at the owner entry. Ranks of each role are contiguous.
constexpr int opposite_rank_begin(int rank, int ranks)
{
    return rank < ranks / 2 ? ranks / 2 : 0;
}

constexpr int lane_peer(int rank, int ranks, int lane, int execution_group = 0)
{
    const int half = ranks / 2;
    const int local = rank % half;
    // Reuse each A endpoint with a different F EID in the second group.
    // An F must not import the same remote Jetty twice in its RA context.
    const int shift = (lane + execution_group) % half;
    const int peer = rank < half ? (local + shift) % half : (local + half - shift) % half;
    return opposite_rank_begin(rank, ranks) + peer;
}

constexpr int lane_pair_ordinal(int ranks, int lane)
{
    return lane / (ranks / 2);
}

constexpr int peer_table_index(int rank, int peer)
{
    return kOwnerPeerTableOffset + (peer < rank ? peer : peer - 1);
}

}  // namespace afd_plugin::cam_v2
