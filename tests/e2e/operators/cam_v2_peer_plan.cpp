// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#include <algorithm>
#include <cassert>
#include <iostream>
#include <set>
#include <tuple>
#include "peer_plan.hpp"

using namespace afd_plugin::cam_v2;
using Edge = std::tuple<int, int, int>;

std::set<Edge> edges(int locals, int peers, bool attention)
{
    std::set<Edge> result;
    for (int rank = 0; rank < locals; ++rank) {
        std::set<int> lanes, targets;
        for (auto [lane, peer] : role_channels(rank, locals, peers, attention)) {
            assert(0 <= peer && peer < peers && 0 <= lane && lane < kOwnerQueueCount);
            const bool unique = result.emplace(attention ? rank : peer, attention ? peer : rank, lane).second;
            assert(unique);
            lanes.insert(lane);
            targets.insert(peer);
        }
        assert(lanes.size() == kOwnerQueueCount && targets.size() == static_cast<size_t>(peers));
    }
    return result;
}

int main()
{
    for (int sources = 1; sources <= kOwnerQueueCount; ++sources) {
        for (int ffn = 1; ffn <= kOwnerQueueCount; ++ffn) {
            const auto send = edges(sources, ffn, true);
            assert(send == edges(ffn, sources, false));
            assert(send.size() == static_cast<size_t>(std::max(sources, ffn) * kOwnerQueueCount));
        }
    }
    std::cout << "Peer coverage, shared lanes and reciprocal channel identities passed\n";
}
