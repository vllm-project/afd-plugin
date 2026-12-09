// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#pragma once

#include "afd_async_dispatch_send_v2/op_kernel/afd_native_dispatch_protocol.hpp"

namespace afd_plugin::native_afd {

inline constexpr int kOwnerQueueCount = deep_ep::afd::kAfdPeerTableOffset;
inline constexpr int kOwnerPeerTableOffset = deep_ep::afd::kAfdPeerTableOffset;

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

}  // namespace afd_plugin::native_afd
