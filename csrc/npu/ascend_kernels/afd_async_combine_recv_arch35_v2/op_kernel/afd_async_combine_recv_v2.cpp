// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "kernel_operator.h"
#include "cam_v2_role_layout_device.hpp"
#include "afd_native_combine_recv_tiling.h"
#include "afd_native_pa_credit_device.hpp"
#include "afd_native_ffn_active_device.hpp"
#include "afd_native_pa_device_round.hpp"
#include "afd_native_return_protocol.hpp"
#include <deep_ep/impls/ep/combine_reduce_epilogue.hpp>

namespace {
using namespace AfdNativeCombineRecvConfig;
constexpr int64_t kNativeTimeoutCycles = 100000000000;

static_assert(sizeof(deep_ep::layout::DeviceContext) == kNativeContextBytes, "Device context extent");
static_assert(sizeof(deep_ep::afd::AfdReturnControl) == kReturnControlBytes, "Return control extent");

template <int Ranks>
__aicore__ __forceinline__ bool MatchPaDeviceSlotZero(
    GM_ADDR buffer, GM_ADDR returnControl, GM_ADDR deviceContext, int32_t rank)
{
    using namespace deep_ep::afd;
    if (deviceContext == nullptr || rank < 0 || rank >= deep_ep::afd::FfnStart<Ranks>()) {
        return false;
    }
    auto* context = reinterpret_cast<__gm__ deep_ep::layout::DeviceContext*>(deviceContext);
    const uint64_t base = AscendC::ReadGmByPassDCache(&context->scaleup_peer_ptrs[rank]);
    const auto payload = reinterpret_cast<uint64_t>(buffer);
    const auto control = reinterpret_cast<uint64_t>(returnControl);
    constexpr auto kReturnOffset = kAfdFfnWorkspaceBytes + sizeof(AfdDispatchControl);
    // Device PA rounds use one registered window. Validate both slot-zero views directly.
    return base != 0 && payload >= base && control >= base &&
        payload - base == kAfdPaNativePayloadOffset && control - base == kReturnOffset &&
        AscendC::ReadGmByPassDCache(&pa_window_directory(reinterpret_cast<GM_ADDR>(base))->window_count) == 1;
}

template <int Ranks, class Spec>
__aicore__ inline void RunPaDeviceCombineRecv(GM_ADDR topkIdx, GM_ADDR buffer, GM_ADDR deviceContext,
    GM_ADDR returnControl, GM_ADDR combinedX, GM_ADDR combinedWeights, const AfdNativeCombineRecvTilingData& tiling)
{
    using namespace deep_ep::afd;
    AscendC::InitSocState();
    const auto generation = tiling.generation;
    const auto quantum = tiling.paCommRoundTokens;
    const auto rounds = AfdNativeCapacity::PaRoundCount(tiling.numTokens, quantum);
    if (rounds == 0 || !AfdNativeCapacity::ValidPaBaseGeneration(generation, quantum) ||
        !MatchPaDeviceSlotZero<Ranks>(buffer, returnControl, deviceContext, tiling.rank)) {
        report_invalid_ffn_active(deviceContext);
        return;
    }
    constexpr int32_t kAllF = (1 << (deep_ep::afd::FfnCount<Ranks>())) - 1;
    auto* ledger = reinterpret_cast<__gm__ AfdPaDeviceRoundLedger*>(returnControl + kAfdPaDeviceRoundLedgerOffset);
    const int finalSlot = (rounds - 1) % kAfdPaDeviceSignalSlots;
    const auto finalGeneration = generation + static_cast<uint64_t>(rounds - 1);
    if (AscendC::GetBlockIdx() == 0) {
        uint64_t admitted = 0;
        if (AscendC::ReadGmByPassDCache(&ledger->mode) == kAfdPaDeviceRoundMode &&
            AscendC::ReadGmByPassDCache(&ledger->last_microbatch) == generation &&
            AscendC::ReadGmByPassDCache(&ledger->sent_microbatch) == generation &&
            AscendC::ReadGmByPassDCache(&ledger->a_round_tokens) == static_cast<uint64_t>(quantum) &&
            AscendC::ReadGmByPassDCache(&ledger->a_microbatch_tokens) == static_cast<uint64_t>(tiling.numTokens) &&
            AscendC::ReadGmByPassDCache(&ledger->a_topk_addr) == reinterpret_cast<uint64_t>(topkIdx) &&
            AscendC::ReadGmByPassDCache(&ledger->retired_microbatch) < generation &&
            tiling.expectedF == kAllF) {
            const auto* context = reinterpret_cast<const __gm__ deep_ep::layout::DeviceContext*>(deviceContext);
            const auto errorStatus = deep_ep::layout::DeviceContext::get_error_status(*context);
            bool complete = false;
            bool advanced = false;
            // DS waited for each predecessor before reusing the dispatch window.
            deep_ep::comm::scalar::timeout_while<kNativeTimeoutCycles>([&](const bool& timeout) __aicore__ {
                if (timeout) {
                    // Let all AIVs observe a failed admission instead of trapping only the poller.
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
            }, 0, errorStatus);
            if (complete) {
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                admitted = generation;
            } else if (advanced) {
                report_invalid_ffn_active(deviceContext);
            } else if (errorStatus != nullptr) {
                AscendC::WriteGmByPassDCache(&errorStatus->code,
                    static_cast<uint32_t>(deep_ep::layout::kBarrierTimeout));
            }
        } else {
            report_invalid_ffn_active(deviceContext);
        }
        AscendC::WriteGmByPassDCache(&ledger->admission, admitted);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::SyncAll<true>();
    if (AscendC::ReadGmByPassDCache(&ledger->admission) != generation) {
        return;
    }

    // The return ledger covers the whole microbatch, so perform Native reduction once.
    deep_ep::afd_combine_recv_impl<false, Ranks, Spec::kExperts, Spec::kTopK, Spec::kHidden, kPaMaxTokensPerRank, kNativeUbBytes,
        Spec::kCores, kNativeTimeoutCycles, false, true>(
        reinterpret_cast<__gm__ bfloat16_t*>(combinedX), reinterpret_cast<__gm__ float*>(combinedWeights),
        reinterpret_cast<__gm__ int64_t*>(topkIdx), reinterpret_cast<__gm__ bfloat16_t*>(buffer),
        nullptr, nullptr, nullptr, deviceContext, reinterpret_cast<const __gm__ AfdReturnControl*>(returnControl),
        tiling.rank, tiling.numTokens, 0, generation);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::SyncAll<true>();
    if (AscendC::GetBlockIdx() == 0) {
        AscendC::WriteGmByPassDCache(&ledger->retired_microbatch, generation);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
}

template <int Ranks, class Spec>
__aicore__ inline void RunNativeCombineRecv(GM_ADDR topkIdx, GM_ADDR buffer, GM_ADDR deviceContext,
    GM_ADDR returnControl, GM_ADDR combinedX, GM_ADDR combinedWeights, const AfdNativeCombineRecvTilingData& tiling)
{
    if (tiling.paCommRoundTokens != 0) {
        RunPaDeviceCombineRecv<Ranks, Spec>(topkIdx, buffer, deviceContext, returnControl, combinedX, combinedWeights, tiling);
        return;
    }
    // The legacy physical-rank layout is incompatible with the compact F slots,
    // even when a caller supplies a narrow view of the owner's control area.
    if (deep_ep::afd::pa_slot_views_match<Ranks, true>(buffer, returnControl, deviceContext, tiling.rank)) {
        auto* ledger = reinterpret_cast<__gm__ deep_ep::afd::AfdPaDeviceRoundLedger*>(
            returnControl + deep_ep::afd::kAfdPaDeviceRoundLedgerOffset);
        if (AscendC::ReadGmByPassDCache(&ledger->mode) != 0) {
            deep_ep::afd::report_invalid_ffn_active(deviceContext);
            return;
        }
    }
    auto* localReturns = reinterpret_cast<const __gm__ deep_ep::afd::AfdReturnControl*>(returnControl);
    AscendC::InitSocState();
    auto* context = reinterpret_cast<__gm__ deep_ep::layout::DeviceContext*>(deviceContext);
    const auto ownerBase = AscendC::ReadGmByPassDCache(context->scaleup_peer_ptrs + tiling.rank);
    const auto role = deep_ep::afd::read_role_layout(reinterpret_cast<__gm__ void*>(ownerBase));
    if (role.source_mask) {
        deep_ep::afd_combine_recv_impl<false, Ranks, Spec::kExperts, Spec::kTopK, Spec::kHidden, deep_ep::afd::kDaWindowTokens,
            kNativeUbBytes, Spec::kCores, kNativeTimeoutCycles, false, true>(
            reinterpret_cast<__gm__ bfloat16_t*>(combinedX), reinterpret_cast<__gm__ float*>(combinedWeights),
            reinterpret_cast<__gm__ int64_t*>(topkIdx), reinterpret_cast<__gm__ bfloat16_t*>(buffer),
            nullptr, nullptr, nullptr, deviceContext, localReturns, tiling.rank, tiling.numTokens,
            static_cast<uint32_t>(tiling.expectedF), tiling.generation);
        return;
    }
    auto* credit = deep_ep::afd::pa_slot_credit(returnControl);
    auto expectedF = static_cast<uint32_t>(tiling.expectedF);
    if (tiling.usePaSlot != 0) {
        AscendC::InitSocState();
        if (!deep_ep::afd::pa_slot_views_match<Ranks>(buffer, returnControl, deviceContext, tiling.rank) ||
            !deep_ep::afd::admit_pa_slot<true, Ranks>(credit, localReturns, tiling.generation, expectedF)) {
            return;
        }
        // The exact generation was observed above, so run the local Native reduction.
        expectedF = 0;
    }
    deep_ep::afd_combine_recv_impl<false, Ranks, Spec::kExperts, Spec::kTopK, Spec::kHidden, kMaxTokensPerRank, kNativeUbBytes,
        Spec::kCores, kNativeTimeoutCycles, false>(
        reinterpret_cast<__gm__ bfloat16_t*>(combinedX), reinterpret_cast<__gm__ float*>(combinedWeights),
        reinterpret_cast<__gm__ int64_t*>(topkIdx), reinterpret_cast<__gm__ bfloat16_t*>(buffer),
        nullptr, nullptr, nullptr, deviceContext,
        localReturns, tiling.rank, tiling.numTokens, expectedF, tiling.generation);
    if (tiling.usePaSlot != 0) {
        deep_ep::afd::retire_pa_slot(credit, tiling.generation);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void afd_async_combine_recv_v2(GM_ADDR topkIdx, GM_ADDR buffer, GM_ADDR deviceContext,
    GM_ADDR returnControl, GM_ADDR combinedX, GM_ADDR combinedWeights, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdNativeCombineRecvTilingData);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR <= 41", AfdNativeCombineRecvTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdNativeCombineRecvTilingData, tilingData, tiling);
    (void)workspace;
#define RUN_CAM_V2(key, world, model, bf, fp) \
    if (TILING_KEY_IS(key)) { \
        AfdNativeCapacity::RunAttentionTransport<AfdNativeCapacity::model, world>(AscendC::GetBlockNum(), \
            [&](auto spec) __aicore__ { \
                RunNativeCombineRecv<world, decltype(spec)>(topkIdx, buffer, deviceContext, returnControl, combinedX, combinedWeights, tilingData); \
            }); \
    }
    CAM_V2_WIRE_SPECS(RUN_CAM_V2)
#undef RUN_CAM_V2
}
