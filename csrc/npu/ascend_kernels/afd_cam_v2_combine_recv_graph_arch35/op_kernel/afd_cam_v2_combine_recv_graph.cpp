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

    // DS publishes the payload. CR owns the transition to Empty after retirement.
    auto* txn = reinterpret_cast<__gm__ CamV2TxnCell*>(txnCell);
    CamV2TxnCell snapshot;
    cam_v2_load_txn_cell(reinterpret_cast<const __gm__ CamV2TxnCell*>(txnCell), snapshot);

    const bool snapshotReady = (snapshot.error == kCamV2TxnErrNone) &&
                               (snapshot.phase == kCamV2TxnPhaseReady);

    // Fail closed: a stale / not-ready / errored txn cell must not silently
    // skip the combine (which would leave the PA slot reserved forever).
    if (!snapshotReady) {
        report_invalid_ffn_active(deviceContext);
        AscendC::SyncAll<true>();
        return;
    }

    auto* localReturns = reinterpret_cast<const __gm__ AfdReturnControl*>(returnControl);
    const uint64_t expectedGeneration = snapshot.base_generation +
        (snapshot.mode == kCamV2TxnModePa ? static_cast<uint64_t>(snapshot.issued_round) : 0ULL);
    const uint32_t expectedF = static_cast<uint32_t>(tiling.expectedF);

    // No fabricated payload on zero tokens: a zero-token transaction still
    // completes the control path (and retires its PA slot) but must not run
    // the native reduction over a fabricated row.
    const int32_t validTokens = static_cast<int32_t>(snapshot.valid_tokens);

    // DA has only a ReturnControl. The PA credit extension is optional.
    auto* credit = tiling.retirePaSlot ? pa_slot_credit(returnControl) : nullptr;
    const bool usePaSlot = tiling.retirePaSlot != 0;
    const bool paDeviceRound = tiling.paCommRoundTokens != 0;

    bool admitted = false;
    if (paDeviceRound) {
        if (validTokens == 0) {
            // Zero-token PA transaction did not claim a ledger generation;
            // retire txnCell back to Empty directly without touching ledger.
            admitted = true;
        } else {
        // PA device-round ledger retirement: validate the ledger and wait for the
        // final round's per-F done/consumed signals, then retire the microbatch.
        auto* ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(
            returnControl + kAfdPaDeviceRoundLedgerOffset);
        constexpr int32_t kAllF = (1 << (deep_ep::afd::FfnCount<Ranks>())) - 1;
        const auto rounds = AfdNativeCapacity::PaRoundCount(validTokens,
            static_cast<int32_t>(tiling.paCommRoundTokens));
        const int finalSlot = (rounds - 1) % kAfdPaDeviceSignalSlots;
        const auto finalGeneration = expectedGeneration + static_cast<uint64_t>(rounds - 1);
        if (AscendC::GetBlockIdx() == 0) {
            uint64_t decision = 0;
            if (rounds == 0 ||
                AscendC::ReadGmByPassDCache(&ledger->mode) != kAfdPaDeviceRoundMode ||
                AscendC::ReadGmByPassDCache(&ledger->last_microbatch) != expectedGeneration ||
                AscendC::ReadGmByPassDCache(&ledger->sent_microbatch) != expectedGeneration ||
                AscendC::ReadGmByPassDCache(&ledger->retired_microbatch) >= expectedGeneration ||
                expectedF != static_cast<uint32_t>(kAllF)) {
                decision = 0;
            } else {
                auto* status = deep_ep::layout::DeviceContext::get_error_status(
                    *reinterpret_cast<const __gm__ deep_ep::layout::DeviceContext*>(deviceContext));
                bool complete = false;
                bool advanced = false;
                deep_ep::comm::scalar::timeout_while<kNativeTimeoutCycles>([&](const bool& timeout) __aicore__ {
                    if (timeout) {
                        complete = false;
                        return true;
                    }
                    complete = true;
                    #pragma unroll
                    for (int f = 0; f < deep_ep::afd::FfnCount<Ranks>(); ++f) {
                        auto& signal = ledger->signals[finalSlot][f % 4].sector[f / 4];
                        const auto done = AscendC::ReadGmByPassDCache(&signal.done);
                        const auto consumed = AscendC::ReadGmByPassDCache(&signal.consumed);
                        complete = complete && done == finalGeneration && consumed == finalGeneration;
                        advanced = advanced || done > finalGeneration || consumed > finalGeneration;
                    }
                    return complete || advanced;
                }, 0, status);
                if (complete) {
                    decision = expectedGeneration;
                } else if (advanced) {
                    report_invalid_ffn_active(deviceContext);
                } else if (status != nullptr) {
                    AscendC::WriteGmByPassDCache(&status->code,
                        static_cast<uint32_t>(deep_ep::layout::kBarrierTimeout));
                }
            }
            AscendC::WriteGmByPassDCache(&ledger->admission, decision);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        AscendC::SyncAll<true>();
        admitted = AscendC::ReadGmByPassDCache(&ledger->admission) == expectedGeneration;
        }
    } else if (usePaSlot) {
        // PA slot path: validate the full expected-F mask and reserve/retire the
        // slot exactly as the original V2 combine-recv does.
        admitted = admit_pa_slot<true, Ranks>(credit, localReturns, expectedGeneration, expectedF);
    } else {
        // DA path: poll the full expected-F mask on the control owner and
        // broadcast failure through the transaction error field.
        if (AscendC::GetBlockIdx() == 0) {
            uint64_t decision = 0;
            auto* status = deep_ep::layout::DeviceContext::get_error_status(
                *reinterpret_cast<const __gm__ deep_ep::layout::DeviceContext*>(deviceContext));
            bool complete = false;
            deep_ep::comm::scalar::timeout_while<kNativeTimeoutCycles>([&](const bool& timeout) __aicore__ {
                if (timeout) {
                    complete = false;
                    return true;
                }
                complete = true;
                #pragma unroll
                for (int f = 0; f < deep_ep::afd::FfnCount<Ranks>(); ++f) {
                    if ((expectedF & (1U << f)) == 0) {
                        continue;
                    }
                    const auto& sector = localReturns->source[f % 4].sector[f / 4];
                    const auto generation = asc_load_dev(const_cast<__gm__ uint64_t*>(&sector.generation));
                    complete = complete && (generation == expectedGeneration);
                }
                return complete;
            }, 0, status);
            if (complete) {
                decision = expectedGeneration;
            } else if (status != nullptr) {
                AscendC::WriteGmByPassDCache(&status->code,
                    static_cast<uint32_t>(deep_ep::layout::kBarrierTimeout));
            }
            if (decision == 0) {
                asc_store_dev(&txn->error, kCamV2TxnErrInvalidRange);
            }
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        AscendC::SyncAll<true>();
        admitted = asc_load_dev(&txn->error) == kCamV2TxnErrNone;
    }

    if (!admitted) {
        if (AscendC::GetBlockIdx() == 0) {
            asc_store_dev(&txn->error, kCamV2TxnErrInvalidRange);
            asc_store_dev(&txn->phase, kCamV2TxnPhaseError);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        AscendC::SyncAll<true>();
        return;
    }

    // Run the native reduction only when there is real payload. A zero-token
    // transaction skips the data path but still retires its slot below.
    if (validTokens > 0) {
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // The stride is the registered layout's capacity, independent of live rows.
        auto* context = reinterpret_cast<__gm__ deep_ep::layout::DeviceContext*>(deviceContext);
        const auto owner = AscendC::ReadGmByPassDCache(context->scaleup_peer_ptrs + tiling.rank);
        const auto role = read_role_layout(reinterpret_cast<__gm__ void*>(owner));
        if (paDeviceRound) {
            deep_ep::afd_combine_recv_impl<false, Ranks, Spec::kExperts, Spec::kTopK, Spec::kHidden,
                kPaMaxTokensPerRank, kNativeUbBytes, kVecCores, kNativeTimeoutCycles, false, true>(
                reinterpret_cast<__gm__ bfloat16_t*>(combinedX), reinterpret_cast<__gm__ float*>(combinedWeights),
                reinterpret_cast<__gm__ int64_t*>(topkIdx), reinterpret_cast<__gm__ bfloat16_t*>(buffer),
                nullptr, nullptr, nullptr, deviceContext, localReturns, tiling.rank,
                validTokens, 0u, expectedGeneration);
        } else if (role.source_mask) {
            deep_ep::afd_combine_recv_impl<false, Ranks, Spec::kExperts, Spec::kTopK, Spec::kHidden,
                deep_ep::afd::kDaWindowTokens, kNativeUbBytes, kVecCores, kNativeTimeoutCycles, false, true>(
                reinterpret_cast<__gm__ bfloat16_t*>(combinedX), reinterpret_cast<__gm__ float*>(combinedWeights),
                reinterpret_cast<__gm__ int64_t*>(topkIdx), reinterpret_cast<__gm__ bfloat16_t*>(buffer),
                nullptr, nullptr, nullptr, deviceContext, localReturns, tiling.rank,
                validTokens, 0u, expectedGeneration);
        } else {
            deep_ep::afd_combine_recv_impl<false, Ranks, Spec::kExperts, Spec::kTopK, Spec::kHidden,
                kMaxTokensPerRank, kNativeUbBytes, kVecCores, kNativeTimeoutCycles, false>(
                reinterpret_cast<__gm__ bfloat16_t*>(combinedX), reinterpret_cast<__gm__ float*>(combinedWeights),
                reinterpret_cast<__gm__ int64_t*>(topkIdx), reinterpret_cast<__gm__ bfloat16_t*>(buffer),
                nullptr, nullptr, nullptr, deviceContext, localReturns, tiling.rank,
                validTokens, 0u, expectedGeneration);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }

    // Real CR retirement: release the PA slot / ledger so DS may reuse it.
    if (paDeviceRound && validTokens > 0) {
        auto* ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(
            returnControl + kAfdPaDeviceRoundLedgerOffset);
        AscendC::SyncAll<true>();
        if (AscendC::GetBlockIdx() == 0) {
            AscendC::WriteGmByPassDCache(&ledger->retired_microbatch, expectedGeneration);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
    } else if (usePaSlot) {
        retire_pa_slot(credit, expectedGeneration);
    }

    AscendC::SyncAll<true>();

    // Final retirement: mark the txn cell phase Empty as the last write so DS
    // can reuse the slot. Keep base_generation for audit.
    if (AscendC::GetBlockIdx() == 0) {
        auto* cell = reinterpret_cast<__gm__ CamV2TxnCell*>(txnCell);
        AscendC::WriteGmByPassDCache(&cell->phase, kCamV2TxnPhaseEmpty);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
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
