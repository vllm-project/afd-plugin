// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "cam_v2_role_layout_device.hpp"
#include "afd_cam_v2_combine_recv_graph_tiling.h"
#include "afd_native_pa_credit_device.hpp"
#include "afd_native_ffn_active_device.hpp"
#include "afd_native_pa_device_round.hpp"
#include "afd_native_return_protocol.hpp"
#include "cam_v2_graph_txn_ascendc.hpp"
#include <deep_ep/impls/ep/combine_reduce_epilogue.hpp>

namespace {
using namespace AfdCamV2CombineRecvGraphConfig;
constexpr int64_t kNativeTimeoutCycles = 100000000000;

static_assert(sizeof(deep_ep::layout::DeviceContext) == kNativeContextBytes, "Device context extent");
static_assert(sizeof(deep_ep::afd::AfdReturnControl) == kReturnControlBytes, "Return control extent");
static_assert(sizeof(afd::cam_v2::graph::CamV2TxnCell) == kTxnCellBytes, "Txn cell extent");

template <int Ranks, class Spec>
__aicore__ inline void RunCamV2CombineRecvGraph(GM_ADDR topkIdx, GM_ADDR buffer, GM_ADDR deviceContext,
    GM_ADDR returnControl, GM_ADDR txnCell, GM_ADDR combinedX, GM_ADDR combinedWeights,
    const AfdCamV2CombineRecvGraphTilingData& tiling)
{
    using namespace deep_ep::afd;
    using namespace afd::cam_v2::graph;

    AscendC::InitSocState();

    // Read the immutable txn-cell snapshot. CR is strictly read-only here:
    // it must not allocate, increment, or write the txn cell or AfdReturnControl.
    CamV2TxnCell snapshot;
    cam_v2_load_txn_cell(reinterpret_cast<const __gm__ CamV2TxnCell*>(txnCell), snapshot);

    const bool snapshotReady = (snapshot.error == kCamV2TxnErrNone) &&
                               (snapshot.phase == kCamV2TxnPhaseReady);

    // Clamp valid_tokens for tiling row=1 when valid_tokens == 0 so the
    // zero-token case still runs the full control validation path.
    uint32_t validTokens = snapshot.valid_tokens;
    if (validTokens == 0) {
        validTokens = 1;
    }

    if (snapshotReady) {
        auto* localReturns = reinterpret_cast<const __gm__ AfdReturnControl*>(returnControl);
        const uint64_t expectedGeneration = snapshot.base_generation +
            (snapshot.mode == kCamV2TxnModePa ? static_cast<uint64_t>(snapshot.issued_round) : 0ULL);

        // Wait for the full expected-F mask in AfdReturnControl, validating
        // every sector generation == expectedGeneration and done.
        bool complete = false;
        deep_ep::comm::scalar::timeout_while<kNativeTimeoutCycles>([&](const bool& timeout) __aicore__ {
            if (timeout) {
                complete = false;
                return true;
            }
            complete = true;
            #pragma unroll
            for (int f = 0; f < deep_ep::afd::FfnCount<Ranks>(); ++f) {
                if ((static_cast<uint32_t>(tiling.expectedF) & (1U << f)) == 0) {
                    continue;
                }
                const auto& sector = localReturns->source[f % 4].sector[f / 4];
                const auto generation = asc_load_dev(const_cast<__gm__ uint64_t*>(&sector.generation));
                complete = complete && (generation == expectedGeneration);
            }
            return complete;
        }, 0, nullptr);

        if (complete) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            deep_ep::afd_combine_recv_impl<false, Ranks, Spec::kExperts, Spec::kTopK, Spec::kHidden,
                kMaxTokensPerRank, kNativeUbBytes, kVecCores, kNativeTimeoutCycles, false, true>(
                reinterpret_cast<__gm__ bfloat16_t*>(combinedX), reinterpret_cast<__gm__ float*>(combinedWeights),
                reinterpret_cast<__gm__ int64_t*>(topkIdx), reinterpret_cast<__gm__ bfloat16_t*>(buffer),
                nullptr, nullptr, nullptr, deviceContext, localReturns, tiling.rank,
                static_cast<int32_t>(validTokens), static_cast<uint32_t>(tiling.expectedF),
                expectedGeneration);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
    }

    // Unconditional SyncAll across all AIVs, even on snapshot error / not-ready.
    AscendC::SyncAll<true>();
}
}  // namespace

extern "C" __global__ __aicore__ void afd_cam_v2_combine_recv_graph(GM_ADDR topkIdx, GM_ADDR buffer,
    GM_ADDR deviceContext, GM_ADDR returnControl, GM_ADDR txnCell, GM_ADDR combinedX,
    GM_ADDR combinedWeights, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdCamV2CombineRecvGraphTilingData);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR <= 41", AfdCamV2CombineRecvGraphTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdCamV2CombineRecvGraphTilingData, tilingData, tiling);
    (void)workspace;
#define RUN_CAM_V2(key, world, model, bf, fp) \
    if (TILING_KEY_IS(key)) { \
        RunCamV2CombineRecvGraph<world, AfdNativeCapacity::WireSpec<AfdNativeCapacity::model, world>>( \
            topkIdx, buffer, deviceContext, returnControl, txnCell, combinedX, combinedWeights, tilingData); \
    }
    CAM_V2_WIRE_SPECS(RUN_CAM_V2)
#undef RUN_CAM_V2
}
