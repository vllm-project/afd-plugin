/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Pipeline input pulls, routed expert computation and Combine writes.
 * Create: 2026-12-22
 * Note: Adapted from DeepGEMM-Ascend. See mega_utils/LICENSE for the upstream MIT notice.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/async_mega_ffn.hpp>
#if AFD_DG_URMA_COMBINE || AFD_DG_URMA_DISPATCH
#include <deep_gemm/comm/urma.hpp>
#endif
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/scheduler/mega_moe.hpp>
#include <deep_gemm/simd/mega_moe.hpp>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace deep_gemm::mega_moe::async_mega_ffn {
using namespace split;

using layout::BLOCK_M;
using layout::BLOCK_N;
using layout::kNumCompletionMBlocks;

// Fixed L1 blocks; choose the MAD shape from each task's actual rows.
constexpr uint32_t kNumL0Stages = 2;
constexpr uint32_t BLOCK_K = L0ASizeBytes / BLOCK_M;

template <uint32_t kMadM>
struct MMAConfig {
    static constexpr uint32_t MAD_M = kMadM;
    static constexpr uint32_t MAD_K = L0ASizeBytes / kNumL0Stages / MAD_M;
    static constexpr uint32_t MAD_N = (L0BSizeBytes / kNumL0Stages / MAD_K) < 128u ? (L0BSizeBytes / kNumL0Stages / MAD_K) : 128u;
    static_assert(MAD_M == 128 or MAD_M == BLOCK_M);
    static_assert(BLOCK_K % MAD_K == 0 and BLOCK_N % MAD_N == 0);
    static_assert(MAD_M * BLOCK_N * sizeof(float) <= L0CSizeBytes);
};

// Both shapes use two 32-KiB slots per operand, so their reuse credits remain valid.
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};

// AIC layout (KiB); shared and routed B occupy the same L1 region
// Memory  Region       Offset  Stages x size
// L1      A                 0      3 x 64
//         routed B        192      3 x 64
//         shared B        192      3 x 64
//         A SF            384      4 x 16
//         B SF            448      4 x 16
// L0A     A                 0      2 x 32
// L0B     B                 0      2 x 32
// L0C     FP32 accum        0      2 x 64 (M128), 1 x 256 (M256)

// Shared B uses A's ready/free credits on the same pipes.
constexpr uint32_t kNumL1AStages = 3, kNumL1BStages = kNumL1AStages, kNumSFStages = 4;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0}, kSFFull{kNumL1AStages};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0}, kSFEmpty{kNumL1AStages};
static_assert(kNumL1AStages + kNumSFStages <= 8);
// AIC/AIV0 L1B: MTE3 -> MTE1 full, MTE1 -> MTE3 empty, flags 0–2
constexpr IntraBlockEvent<0> kL1BFull{0}, kL1BEmpty{0};

// AIV0: FP4 0–3, full-tile NZ 0–1
constexpr uint32_t kNumFP4Stages = 4;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kFP4Full{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kFP4Empty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};
constexpr uint32_t kPayloadRetiredID = 14;
// AIV1: two 128-row epilogue buffers per Linear1 M-block
constexpr uint32_t kNumEpilogueStages = 2;
constexpr uint32_t STORE_BLOCK_M = BLOCK_M / kNumEpilogueStages;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kTopkFull{1};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kTopkEmpty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kQuantFull{0};
// AIC/AIV1 Linear1: FIX -> V full, MTE3 -> FIX empty
constexpr IntraBlockEvent<1> kLinear1Full{0}, kLinear1Empty{0};
// AIC/AIV1 Linear2: FIX -> MTE3 full, MTE3 -> FIX empty
constexpr IntraBlockEvent<1> kLinear2Full{kNumEpilogueStages}, kLinear2Empty{kNumEpilogueStages};

// AIV1: pull events 0–2; push is limited by UB capacity and 32 BufferIDs, or 3 with early reduction
constexpr uint32_t kNumPullStages = 3;
// Per AIV1 and scheduler turn. A turn never crosses an expert M-block.
constexpr uint32_t kNumCommRowsPerStep = 2;
constexpr uint32_t kNumPushStages = 32, kNumPushStagesWithEarlyReduce = 3;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPullFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPullEmpty{0};
// AIV0/AIV1: reduce events 5–7, UB reuse, and output completion
constexpr uint32_t kNumReduceStages = 2, kMaxReduceStages = 3;
static_assert(kNumPullStages + kMaxReduceStages <= kNumPipeEvents);
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kReduceInputsEmpty{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kOutputRowEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kEarlyReduceReadsDone{4};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kReadDone{2}, kCommDone{3};
// Both AIVs notify AIC when their local workspace reads have retired
constexpr uint32_t kCleanupReadyID = 4;

// CANN 9.2 forwards mode 12 but does not name write-through-share in its C API enum
constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

// Keep DG's FP4 unpack and L1B credits. The A rank owns the entire reduction.
template <const auto& kWorkspace, bool kLowLatency>
__aicore__ inline void aiv0_weight_pipeline(GM buffer, uint32_t num_tokens, uint32_t num_routed_m_blocks,
                                            const layout::Weights& weights, uint32_t core_idx) {
    constexpr auto& kConfig = kWorkspace.config;

    constexpr uint32_t FRAC_K = get_frac_k<uint8_t>();
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    constexpr ub_ptr<uint8_t> ub_fp4(1, L0BSizeBytes / 2);
    constexpr ub_ptr<uint8_t> ub_nz(1, L0BSizeBytes, ub_fp4.offset(kNumFP4Stages));
    constexpr uint32_t kNumNZStages = 2;
    static_assert(ub_nz.offset(kNumNZStages) <= UBSizeBytes);
    // Initialize UB reuse credits; AIC releases the initial L1B credits
    notify<PIPE_V, PIPE_MTE2, kNumFP4Stages>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);

    sched::LinearTaskState schedule{{0, 0, ~0u, ~0u}};
    sched::ExpertCursor<kWorkspace, kLowLatency> expert_cursors[2]{};
    uint32_t fp4_stage_idx = 0, nz_stage_idx = 0;
    uint32_t l1b_stage_idx = 0;

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace, kLowLatency>(num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase);
        if (block_phase == sched::BlockPhase::kDone)
            break;

        // Select task weights
        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1;
        const uint32_t num_n_blocks = is_linear1 ? kConfig.get_num_linear1_n_blocks() : kConfig.get_num_linear2_n_blocks();
        const uint32_t num_k = is_linear1 ? kConfig.hidden : kConfig.intermediate_hidden;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const auto weight_l2_hint = pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : (expert_cursors[layer_idx].num_expert_m_blocks > 1 ?
                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP);
        const uint64_t weight_block_idx =
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const auto weight_data = (is_linear1 ? weights.l1.data : weights.l2.data) +
                                 weight_block_idx * BLOCK_N * (num_k / 2);

        for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
            // valid_k remains a multiple of MAD_K, including the final K block
            const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);

            // Load packed FP4
            wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            copy_gm_to_ub(ub_fp4[fp4_stage_idx],
                          const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(k_idx) * BLOCK_N / 2),
                          valid_k * BLOCK_N / 2, weight_l2_hint);
            notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);

            // Expand FP4 to FP8 NZ at 1/64 scale; weight SFs compensate
            wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
            wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
            vf_cast_fp4_to_fp8_scaled<BLOCK_N * BLOCK_K>(ub_fp4[fp4_stage_idx].ptr(), ub_nz[nz_stage_idx].ptr());
            notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);

            // Publish L1B to AIC
            wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
            wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
            asc_copy_ub2l1(l1b[l1b_stage_idx].template ptr<uint8_t>(), ub_nz[nz_stage_idx].ptr(), BLOCK_K / FRAC_K, BLOCK_N, 0, 0);
            notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
            notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
            fp4_stage_idx = (fp4_stage_idx + 1) % kNumFP4Stages;
            nz_stage_idx = (nz_stage_idx + 1) % kNumNZStages;
            l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;
        }
    }
}

// AIC: shared and routed GEMMs
template <const auto& kWorkspace, bool kLowLatency>
__aicore__ inline void aic_gemm_pipeline(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx,
                                         const layout::Weights& weights, uint32_t core_idx, __gm__ uint64_t* profile) {
    const auto start = cycle();
    uint64_t dispatch_wait = 0, linear1_wait = 0, ring_wait = 0;
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BLOCK_M, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumL1AStages));
    constexpr uint32_t kNumSFPairsPerChunk = (L1SizeBytes - l1b.offset(kNumL1BStages)) / (kNumSFStages * (BLOCK_M + BLOCK_N) * sizeof(int16_t));
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kNumSFPairsPerChunk, l1b.offset(kNumL1BStages));
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kNumSFPairsPerChunk, l1_sfa.offset(kNumSFStages));
    // FIX destination in AIV1 UB, matching aiv1_epilogue_comm
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    static_assert(kNumSFPairsPerChunk > 0 and kNumSFPairsPerChunk % (BLOCK_K / MX_SF_DIVISOR) == 0);
    static_assert(l1_sfb.offset(kNumSFStages) <= L1SizeBytes, "L1 overflow");

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;
    const bool reuse_shared_weights = num_shared_m_blocks > 1;
    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer);

    // Initialize reuse credits
    asc_set_mmad_direction_n();
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);

    sched::LinearTaskState schedule;
    sched::ExpertCursor<kWorkspace, kLowLatency> expert_cursors[2]{};
    uint32_t l1_stage_idx = 0;
    uint32_t sf_stage_idx = 0;
    uint32_t num_issued_gemms = 0;
    bool routed_l1b_initialized = false;
    uint32_t l0a_stage_idx = 0, l0b_stage_idx = 0;
    bool wait_before_l0a_load = true;
    // The claim is already visible on every core before entering the pipeline.
    const uint32_t num_routed_m_blocks = kHasSharedExperts ? 0 :
        asc_load_dev(kWorkspace.routed_m_block_count.get_ptr(buffer));

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace, kLowLatency>(
            num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase);
        if (block_phase == sched::BlockPhase::kDone)
            break;

        // Decode the GEMM task
        constexpr bool is_shared = kHasSharedExperts;
        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1 or block_phase == sched::BlockPhase::kSharedLinear1;

        // Shared experts widen Linear1 N and Linear2 K
        const uint32_t intermediate_hidden = is_shared ? kConfig.shared_intermediate_hidden : kConfig.intermediate_hidden;
        const uint32_t num_linear1_n_blocks = intermediate_hidden / (BLOCK_N / 2);
        const uint32_t num_n_blocks = is_linear1 ? num_linear1_n_blocks : kConfig.hidden / BLOCK_N;
        const uint32_t num_k = is_linear1 ? kConfig.hidden : intermediate_hidden;
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
            expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const auto weight_sf_l2_hint = (is_shared ? reuse_shared_weights : pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end) ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);
        const uint64_t weight_block_idx = is_shared ? n_block_idx :
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const uint64_t sf_offset = weight_block_idx * num_sf_pairs * BLOCK_N;
        const auto task_weights = is_linear1 ? (is_shared ? weights.shared_l1 : weights.l1) : (is_shared ? weights.shared_l2 : weights.l2);

        // Hand L1B over to AIV0 after shared tasks
        if (not is_shared and not routed_l1b_initialized) {
            l1_stage_idx = 0;
            notify_intra_block<PIPE_MTE1, 0, kNumL1BStages>(kL1BEmpty);
            routed_l1b_initialized = true;
        }

        // Select input data and scales
        const uint32_t input_block_idx = is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx);
        const auto input_layout = is_linear1 ?
            (is_shared ? kWorkspace.input.acts : kWorkspace.routed.l1_acts) :
            (is_shared ? kWorkspace.shared_l2_acts : kWorkspace.routed.l2_acts);
        const uint64_t input_m_idx = static_cast<uint64_t>(input_block_idx) * BLOCK_M;
        const auto input = input_layout.data.get_ptr(buffer, input_m_idx * num_k);
        const auto input_sf = input_layout.sf.get_ptr(buffer, input_m_idx * num_sf_pairs);

        const auto compute = [&]<uint32_t MAD_M>() __aicore__ {
            constexpr uint32_t MAD_N = MMAConfig<MAD_M>::MAD_N, MAD_K = MMAConfig<MAD_M>::MAD_K;
            constexpr l0a_ptr<float8_e4m3_t> l0a(MAD_M, MAD_K);
            constexpr l0b_ptr<float8_e4m3_t> l0b(MAD_N, MAD_K);
            constexpr l0c_ptr<float> l0c(MAD_M, MAD_N);
            for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
                // valid_k remains a multiple of MAD_K, including the final K block
                const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);
                const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
                const uint32_t num_chunk_pairs = min(kNumSFPairsPerChunk, num_sf_pairs - sf_pair_idx);

                // Load shared FP8 weights
                if (is_shared) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                    const uint64_t weight_offset = weight_block_idx * BLOCK_N * num_k;
                    asc_set_gm2l1_loop_size(1, 1);
                    asc_copy_gm2l1_align(l1b[l1_stage_idx].template ptr<uint8_t>(),
                                         const_cast<__gm__ uint8_t*>(task_weights.data + weight_offset + k_idx * BLOCK_N),
                                         1, BLOCK_N * valid_k, 0, 0, false,
                                         reuse_shared_weights ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                         BLOCK_N * BLOCK_K, BLOCK_N * BLOCK_K);
                }

                // Load weight scales once per SF chunk
                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    copy_gm_to_l1_mx(l1_sfb[sf_stage_idx],
                                     gm_ptr<int16_t, Major::MN>(BLOCK_N, reinterpret_cast<uintptr_t>(task_weights.sf + sf_offset + sf_pair_idx * BLOCK_N)),
                                     BLOCK_N, num_chunk_pairs, weight_sf_l2_hint);
                }

                // Prefetch independent weights before waiting for activations
                if (k_idx == 0 and (not is_shared or not is_linear1)) {
                    const auto before_wait = cycle();
                    comm::wait_for_block<kWorkspace>(buffer, rank_idx,
                                                     is_linear1 ? layout::kDispatched : layout::kLinear1Ready,
                                                     (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx,
                                                     is_linear1 ? kNumAICores : num_linear1_n_blocks);
                    if constexpr (kProfile) {
                        if (is_linear1)
                            dispatch_wait += cycle() - before_wait;
                        else
                            linear1_wait += cycle() - before_wait;
                    }
                }

                // Load activations and scales
                if (not is_shared)
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                copy_gm_to_l1(l1a[l1_stage_idx],
                              gm_ptr<float8_e4m3_t, Major::K>(num_k, reinterpret_cast<uintptr_t>(input + k_idx)),
                              valid_m, valid_k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx);

                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    if (is_linear1) {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::K>(num_sf_pairs, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    } else {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::MN>(BLOCK_M, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx * BLOCK_M)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }

                    // One completion covers both scale loads on the same MTE2 queue
                    notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                }

                // Wait for L1 inputs
                wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx);
                if (not is_shared)
                    wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1_stage_idx);

                // Double-buffer A and B across K
                for (uint32_t k_mad_idx = 0; k_mad_idx < valid_k; k_mad_idx += MAD_K) {
                    const uint32_t sf_pair_idx_in_chunk = (sf_pair_idx + k_mad_idx / MX_SF_DIVISOR) % kNumSFPairsPerChunk;
                    const auto l0a_mad = l0a[l0a_stage_idx].as_mad_aligned(aligned_valid_m, MAD_K);
                    // A reuse is covered by the preceding split-N B wait, or this B wait.
                    if (wait_before_l0a_load)
                        wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                    copy_l1_to_l0a(l0a_mad, l1a[l1_stage_idx], 0, k_mad_idx);
                    if (sf_pair_idx % kNumSFPairsPerChunk == 0 and k_mad_idx == 0)
                        wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                    copy_l1_to_l0a_mx(l0a_mad, l1_sfa[sf_stage_idx], 0, sf_pair_idx_in_chunk, MAD_K);
                    const bool is_last_k = k_idx + k_mad_idx + MAD_K == num_k;

                    for (uint32_t n_idx = 0; n_idx < BLOCK_N; n_idx += MAD_N) {
                        const auto l0c_mad = l0c[n_idx / MAD_N].as_mad_aligned(aligned_valid_m, MAD_N);
                        if (n_idx != 0 or not wait_before_l0a_load)
                            wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        const auto l0b_stage = l0b_ptr<float8_e4m3_t>(MAD_N, MAD_K, l0b_stage_idx * (L0BSizeBytes / kNumL0Stages));
                        copy_l1_to_l0b(l0b_stage, l1b[l1_stage_idx], n_idx, k_mad_idx);
                        copy_l1_to_l0b_mx(l0b_stage, l1_sfb[sf_stage_idx], n_idx, sf_pair_idx_in_chunk, MAD_K);
                        // B readiness also covers the earlier A/scales loads on the same MTE1 queue
                        notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        mad(l0c_mad, l0a_mad, l0b_stage, aligned_valid_m, MAD_N, MAD_K,
                            is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                            k_idx + k_mad_idx == 0);
                        notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        l0b_stage_idx = (l0b_stage_idx + 1) % kNumL0Stages;
                        if (not is_last_k)
                            continue;

                        if (n_idx == 0 and block_phase == sched::BlockPhase::kLinear2 and pool_block_idx >= kConfig.get_num_ring_blocks()) {
                            const uint32_t block_end = ceil_div(pool_block_idx - kConfig.get_num_ring_blocks() + 1, kNumCompletionMBlocks) * kNumCompletionMBlocks;
                            const auto before_wait = cycle();
                            comm::wait_for_block<kWorkspace>(buffer, rank_idx, layout::kCombineSent,
                                                             num_shared_m_blocks + block_end - 1, kNumAICores);
                            if constexpr (kProfile)
                                ring_wait += cycle() - before_wait;
                        }
                        // One epilogue credit covers BLOCK_N columns
                        const uint32_t fix_step_m = is_linear1 ? STORE_BLOCK_M : valid_m;
                        for (uint32_t m_idx_in_block = 0; m_idx_in_block < valid_m; m_idx_in_block += fix_step_m) {
                            const uint32_t fix_stage_idx = is_linear1 ? m_idx_in_block / STORE_BLOCK_M : num_issued_gemms % kNumEpilogueStages;
                            if (n_idx == 0)
                                wait_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Empty : kLinear2Empty, fix_stage_idx);
                            if (is_linear1) {
                                copy_l0c_to_ub(ub_ptr<bfloat16_t>(STORE_BLOCK_M, BLOCK_N, ub_accum[fix_stage_idx].addr + n_idx * sizeof(bfloat16_t)), l0c_mad.offset_nz_m(m_idx_in_block),
                                               min(STORE_BLOCK_M, valid_m - m_idx_in_block), MAD_N, asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                            } else {
                                // Store shared output to combine; routed output to the ring
                                const auto output_base = is_shared ? combine_input : routed_output;
                                const uint64_t output_m_idx = is_shared ?
                                    kConfig.get_combine_m_idx(kConfig.num_topk, static_cast<uint64_t>(pool_block_idx) * BLOCK_M) :
                                    kConfig.get_ring_m_idx(pool_block_idx);
                                copy_l0c_to_gm(output_base + output_m_idx * kConfig.hidden + n_block_idx * BLOCK_N + n_idx, l0c_mad, valid_m, MAD_N, kConfig.hidden,
                                               AFD_DG_URMA_COMBINE ? asc_store_l2_cache_mode::NOTALLOC_CLEAN : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                            }
                            if (n_idx + MAD_N == BLOCK_N)
                                notify_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Full : kLinear2Full, fix_stage_idx);
                        }
                    }
                    wait_before_l0a_load = BLOCK_N == MAD_N;
                    l0a_stage_idx = (l0a_stage_idx + 1) % kNumL0Stages;
                }

                // Release L1 after the last L0 load
                if (not is_shared)
                    notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1_stage_idx);
                notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                l1_stage_idx = (l1_stage_idx + 1) % kNumL1AStages;
                if ((sf_pair_idx + BLOCK_K / MX_SF_DIVISOR) % kNumSFPairsPerChunk == 0 or k_idx + valid_k == num_k) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    sf_stage_idx = (sf_stage_idx + 1) % kNumSFStages;
                }
            }
        };
        if (valid_m <= 128)
            compute.template operator()<128>();
        else
            compute.template operator()<BLOCK_M>();

        asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);
    }
    if constexpr (kHasSharedExperts)
        asc_sync_data_barrier(DSB_DDR);
    const auto issued = cycle();
    asc_sync_block_wait(PIPE_S, kCleanupReadyID);
    // Each AIC has observed both local readers; join before clearing shared controls.
    asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
    asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
    if constexpr (kProfile) {
        if (core_idx == 0) {
            const auto joined = cycle();
            asc_store_dev(profile + 3, issued - start);
            asc_store_dev(profile + 4, dispatch_wait);
            asc_store_dev(profile + 5, linear1_wait);
            asc_store_dev(profile + 6, ring_wait);
            asc_store_dev(profile + 7, joined - issued);
        }
    }
    for (uint32_t stage_idx = 0; stage_idx < layout::kNumProgressStages; ++ stage_idx)
        for (uint32_t counter_idx = core_idx; counter_idx < (num_shared_m_blocks + num_routed_m_blocks) * layout::kNumProgressShards; counter_idx += kNumAICores)
            asc_store_dev(kWorkspace.progress.blocks.get_ptr(buffer, stage_idx * kWorkspace.num_max_progress_blocks * layout::kNumProgressShards + counter_idx), uint32_t{0});
    asc_store_dev(kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx), uint32_t{0});
    asc_sync_data_barrier(DSB_DDR);
}

#if AFD_DG_URMA_DISPATCH
// A switched reader has one SQ/CQ for all sources. Direct CTPs have a
// distinct local EID per A-F pair, so a merged M-block may touch four SQs.
// Track a logical completion per block and retire it only after every
// participating queue has acknowledged its own fenced prefix.
template <bool Direct>
struct DispatchReader {
    static constexpr uint32_t kWindow = 4;
    static constexpr uint32_t kDescriptors = 2 * ceil_div(BLOCK_M, kNumAICores) + 1;
    static constexpr uint32_t kQueues = Direct ? kAttention : 1;
    static constexpr uint32_t kRanks = Direct ? 2 : kWorld;
    using State = urma::State<kRanks>;
    static constexpr uint32_t kStateBytes = aligned(sizeof(State) * kQueues, urma::kNumWQEBBBytes);
    static constexpr uint32_t kStride = kDescriptors * urma::kNumWQEBBBytes;
    static constexpr uint32_t kBytes = kStateBytes + kQueues * kStride;
    __ubuf__ State* states;
    __ubuf__ uint8_t* stages;
    urma::Jetty<kRanks, 1, kDescriptors, kReadDone> queue;
    uint32_t completions = 0, completed = 0, num_written_wqes = 0;
    uint32_t active = 0, pending[kWindow]{};

    __aicore__ void select(uint32_t i) {
        queue.state = states + i;
        queue.wqe_stages = reinterpret_cast<__ubuf__ uint64_t*>(stages + i * kStride);
    }

    __aicore__ DispatchReader(__ubuf__ uint8_t* scratch, __gm__ void* channels,
                             uint32_t rank, uint32_t core, uint32_t members):
        states(reinterpret_cast<__ubuf__ State*>(scratch)), stages(scratch + kStateBytes),
        queue(states, reinterpret_cast<__ubuf__ uint64_t*>(stages), Direct ? 1u : rank) {
        for (uint32_t i = 0; i < kQueues; ++i) {
            if (Direct && !(members & (1u << i)))
                continue;
            select(i);
            // Mesh tables are indexed by physical A rank. F is local rank 1
            // and its peer is rank 0 in every two-rank table.
            if constexpr (Direct)
                queue.init(reinterpret_cast<__gm__ void*>(asc_load_dev(static_cast<__gm__ uint64_t*>(channels) + i)), core);
            else
                queue.init(channels, core + (AFD_DG_URMA_COMBINE ? kNumAICores : 0));
            const auto q = queue.state;
            if (q->sq_depth <= kWindow * kDescriptors + 4 || q->cq_depth < kWindow ||
                q->completed != q->completions) {
                __asc_aicore::printf("URMA Dispatch invalid queue rank=%u sq=%u cq=%u\n", rank, q->sq_depth, q->cq_depth);
                trap();
            }
        }
        queue.begin_stage(0);
    }

    __aicore__ void read(uint32_t peer, uint64_t offset, __gm__ void* dst, uint32_t bytes) {
        const uint32_t i = Direct ? peer : 0;
        select(i);
        const auto q = queue.state;
        // The rows of different sources may interleave inside the same block.
        queue.num_written_wqes = q->head - q->committed_head;
        q->head = queue.read_at(q->head, Direct ? 0 : peer, offset, dst, bytes);
        active |= 1u << i;
        ++num_written_wqes;
    }

    __aicore__ void flush() {
        pending[completions % kWindow] = active;
        ++completions;
        for (uint32_t i = 0; i < kQueues; ++i) {
            if (!(active & (1u << i)))
                continue;
            select(i);
            const auto q = queue.state;
            queue.stage_head = q->committed_head;
            queue.num_written_wqes = q->head - q->committed_head;
            queue.append_checkpoint(q->head);
            queue.advance_checkpoint();
            queue.flush_stage(false);
        }
        // One MTE3 credit covers all per-peer descriptor stores for this block.
        notify<PIPE_MTE3, PIPE_S>(kReadDone);
    }

    __aicore__ void acquire() {
        queue.begin_stage(0);
        num_written_wqes = 0;
    }

    __aicore__ void commit() {
        for (uint32_t i = 0; i < kQueues; ++i) {
            if (active & (1u << i)) {
                select(i);
                queue.commit();
            }
        }
        active = 0;
    }

    __aicore__ uint32_t poll() {
        if (completed == completions)
            return completed;
        auto& mask = pending[completed % kWindow];
        for (uint32_t i = 0; i < kQueues; ++i) {
            if (!(mask & (1u << i)))
                continue;
            select(i);
            const uint32_t before = queue.state->completed;
            if (queue.poll() != before)
                mask &= ~(1u << i);
        }
        if (!mask)
            ++completed;
        return completed;
    }
};
#endif

#if AFD_DG_URMA_COMBINE
// A switched SQ can address every A. On Mesh each A has its own SQ, so a
// logical group is complete only after its last destination acknowledges it.
template <bool Direct>
struct CombineWriter {
    static constexpr uint32_t kRows = ceil_div(BLOCK_M, kNumAICores);
    static constexpr uint32_t kQueues = Direct ? kAttention : 1;
    static constexpr uint32_t kRanks = Direct ? 2 : kWorld;
    using State = urma::State<kRanks>;
    static constexpr uint32_t kStateBytes = aligned(sizeof(State) * kQueues, urma::kNumWQEBBBytes);
    static constexpr uint32_t kStride = (kRows + 1) * urma::kNumWQEBBBytes;
    static constexpr uint32_t kBytes = kStateBytes + kQueues * kStride;
    __ubuf__ State* states;
    __ubuf__ uint8_t* stages;
    urma::Jetty<kRanks, 1, kRows + 1, kCommDone> queue;
    // One checkpoint at a time. Wait for every Mesh destination in the group.
    uint32_t active = 0, group = 0, pending = 0;

    __aicore__ void select(uint32_t i) {
        queue.state = states + i;
        queue.wqe_stages = reinterpret_cast<__ubuf__ uint64_t*>(stages + i * kStride);
    }

    __aicore__ CombineWriter(__ubuf__ uint8_t* scratch, __gm__ void* channels,
                            uint32_t rank, uint32_t core, uint32_t members):
        states(reinterpret_cast<__ubuf__ State*>(scratch)), stages(scratch + kStateBytes),
        queue(states, reinterpret_cast<__ubuf__ uint64_t*>(stages), Direct ? 1u : rank) {
        for (uint32_t i = 0; i < kQueues; ++i) {
            if (Direct && !(members & (1u << i)))
                continue;
            select(i);
            if constexpr (Direct)
                queue.init(reinterpret_cast<__gm__ void*>(asc_load_dev(static_cast<__gm__ uint64_t*>(channels) + i)), core);
            else
                queue.init(channels, core);
            const auto q = queue.state;
            if (q->sq_depth <= kNumCompletionMBlocks * kRows + 1 + 4 ||
                !q->cq_depth || q->completed != q->completions) {
                __asc_aicore::printf("URMA Combine invalid queue rank=%u sq=%u cq=%u\n",
                                     rank, q->sq_depth, q->cq_depth);
                trap();
            }
        }
        acquire();
    }

    __aicore__ bool outstanding() const {
        if constexpr (Direct)
            return pending != 0;
        return states->completions != states->completed;
    }

    __aicore__ void write(uint32_t peer, uint64_t offset, __gm__ const void* src, uint32_t bytes) {
        if constexpr (Direct) {
            select(peer);
            active |= 1u << peer;
            queue.num_written_wqes = queue.state->head - queue.state->committed_head;
        }
        const auto q = queue.state;
        q->head = queue.write_at(q->head, Direct ? 0 : peer, offset, src, bytes);
    }

    // Empty groups have no CQE and retire immediately.
    __aicore__ bool flush(bool checkpoint) {
        if constexpr (!Direct) {
            const bool idle = states->head == states->start_head;
            if (checkpoint && !idle) {
                queue.append_checkpoint(states->head);
                queue.advance_checkpoint();
            }
            queue.flush_stage();
            return checkpoint && idle;
        } else {
            group |= active;
            const bool idle = !group;
            if (checkpoint && !idle) {
                // Include peers last written in earlier blocks of this group.
                pending = group;
                active = group;
                group = 0;
            }
            for (uint32_t i = 0; i < kQueues; ++i) {
                if (!(active & (1u << i)))
                    continue;
                select(i);
                const auto q = queue.state;
                queue.stage_head = q->committed_head;
                queue.num_written_wqes = q->head - q->committed_head;
                if (checkpoint) {
                    queue.append_checkpoint(q->head);
                    queue.advance_checkpoint();
                }
                queue.flush_stage(false);
            }
            notify<PIPE_MTE3, PIPE_S>(kCommDone);
            return checkpoint && idle;
        }
    }

    __aicore__ void acquire() {
        queue.begin_stage(Direct ? 0u : states->head);
    }

    __aicore__ void commit() {
        if constexpr (!Direct) {
            queue.commit();
        } else {
            for (uint32_t i = 0; i < kQueues; ++i) {
                if (active & (1u << i)) {
                    select(i);
                    queue.commit();
                }
            }
            active = 0;
        }
    }

    __aicore__ bool poll() {
        if constexpr (!Direct) {
            const uint32_t before = states->completed;
            return queue.poll() != before;
        } else {
            for (uint32_t i = 0; i < kQueues; ++i) {
                if (!(pending & (1u << i)))
                    continue;
                select(i);
                const uint32_t before = queue.state->completed;
                if (queue.poll() != before)
                    pending &= ~(1u << i);
            }
            return pending == 0;
        }
    }
};
#endif

template <uint32_t Group, bool kLowLatency, bool kDirect = false, bool kDirectWrite = false>
__aicore__ inline void aiv1_epilogue_comm(GM buffer, uint32_t num_tokens, uint32_t rank_idx,
                                         float activation_clamp, uint32_t core_idx, layout::SymBuffer sym,
                                         uint32_t selection, uint32_t interleaved, uint64_t step, __gm__ void* channels,
                                         __gm__ void* writes, __gm__ uint64_t* profile, __gm__ void* read_routes = nullptr) {
    constexpr bool kUrmaRead = AFD_DG_URMA_DISPATCH;
    constexpr auto& kWorkspace = kF<Group>;
    constexpr uint32_t width = kWorkspace.config.num_ranks;
    GM sources[width];
    uint32_t attention_mask = 0;
    __gm__ Inbox* inputs[width];
    #pragma unroll
    for (uint32_t m = 0; m < width; ++m) {
        const uint32_t src = member_lane<Group>(selection, m);
        if constexpr (kDirect || kDirectWrite) {
            if (m < member_count<Group>(selection))
                attention_mask |= 1u << (src / kSlots);
        }
        auto base = peer(sym, src / kSlots);
        if constexpr (!kUrmaRead) {
            if (read_routes)
                base = reinterpret_cast<GM>(asc_load_dev(static_cast<__gm__ uint64_t*>(read_routes) + src / kSlots));
        }
        sources[m] = base + slot_offset(src % kSlots);
        inputs[m] = inbox<Group>(local_base(sym), src);
    }
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr uint32_t kNumOutputSFPairs = 2;
    constexpr uint32_t kNumUBAlignmentBytes = 32;

    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    constexpr ub_ptr<float> ub_route_weights(1, STORE_BLOCK_M, ub_accum.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_output_sf(kNumOutputSFPairs, STORE_BLOCK_M, ub_route_weights.offset(1));

    constexpr ub_ptr<float8_e4m3_t> ub_pull_token(1, kConfig.hidden, ub_output_sf.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_pull_sf(1, aligned(kConfig.num_input_sf_pairs * sizeof(int16_t), kNumUBAlignmentBytes) / sizeof(int16_t),
                                         ub_pull_token.offset(kNumPullStages));

    constexpr ub_ptr<uint32_t> ub_progress_delta(1, kNumUBAlignmentBytes / sizeof(uint32_t), aligned(ub_pull_sf.offset(kNumPullStages), kNumUBAlignmentBytes));
#if AFD_DG_URMA_DISPATCH
    using Reader = DispatchReader<kDirect>;
    constexpr uint32_t kReadWindow = Reader::kWindow;
    constexpr auto read_state_addr = aligned(ub_pull_token.addr, urma::kNumWQEBBBytes);
    // URMA reuses the MTE pull region for queue state and staged descriptors.
    static_assert(read_state_addr + Reader::kBytes <= ub_progress_delta.addr);
    static_assert(kReadWindow <= kConfig.get_num_ring_blocks());
    Reader reader(reinterpret_cast<__ubuf__ uint8_t*>(read_state_addr),
                  kDirect ? read_routes : channels, rank_idx, core_idx, attention_mask);
    uint32_t read_blocks[kReadWindow]{};
#endif
#if AFD_DG_URMA_COMBINE
    using Writer = CombineWriter<kDirectWrite>;
    static_assert(kNumCompletionMBlocks <= kConfig.get_num_ring_blocks());
    constexpr auto state_addr = aligned(ub_progress_delta.offset(1), urma::kNumWQEBBBytes);
    static_assert(state_addr + Writer::kBytes <= UBSizeBytes);
    Writer writer(reinterpret_cast<__ubuf__ uint8_t*>(state_addr), writes, rank_idx, core_idx, attention_mask);
#else
    constexpr ub_ptr<bfloat16_t> ub_push_token(1, kConfig.hidden, ub_progress_delta.offset(1));
    constexpr uint32_t num_push_stages = (UBSizeBytes - ub_push_token.addr) / ub_push_token.size_per_stage();
    static_assert(num_push_stages >= 3 && num_push_stages <= kNumPushStages);
#endif
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;

    notify_intra_block<PIPE_MTE3, 1, kNumEpilogueStages>(kLinear1Empty);
    notify_intra_block<PIPE_S, 1, kNumEpilogueStages>(kLinear2Empty);
    notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    if constexpr (!kUrmaRead)
        notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);

    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);

    const uint32_t num_routed_m_blocks = asc_load_dev(kWorkspace.routed_m_block_count.get_ptr(buffer));
    for (uint32_t i = 0; i < ub_progress_delta.shape_n; ++ i)
        ub_progress_delta.ptr()[i] = i == 0;
    asc_sync_data_barrier(DSB_UB);
    const auto publish_block_progress = [&](layout::ProgressStage stage, uint32_t slot_idx) __aicore__ {
        const auto progress = kWorkspace.progress.blocks.get_ptr(buffer, kConfig.get_progress_idx(stage, slot_idx, core_idx % layout::kNumProgressShards, kWorkspace.num_max_progress_blocks));
        // FIX has retired; only the other stages need to follow MTE3 stores.
        if (stage == layout::kLinear2Ready) {
            asc_atomic_add(progress, uint32_t{1});
            return;
        }
        asc_sync_data_barrier(DSB_DDR);
        // MTE3 orders payload stores before the progress atomic
        asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_add_int32();
        copy_ub_to_gm(progress, ub_progress_delta.ptr(), 1, ub_progress_delta.shape_n, kNumUBAlignmentBytes, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
        asc_set_atomic_none();
    };

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);

    struct DispatchPullState {
        uint32_t pool_block_idx = 0;
        uint32_t stage_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
        sched::ExpertCursor<kWorkspace, kLowLatency> expert;

        uint32_t expert_m_begin;
        uint32_t prefix[width];
        uint32_t src_m_stride = 1;
        uint32_t src_m_idx = 0;
        uint32_t src_m_step = 0;
    };
    DispatchPullState pull{.m_idx_in_block = core_idx};

    // Sample the AIV1 paired with AIC0. No extra fence, completion poll or
    // cross-core clock subtraction. The issue spans can overlap DMA and GEMM.
    const auto pending_sources = [&]() __aicore__ -> uint64_t {
        uint64_t mask = 0;
        if constexpr (kProfile) {
            if (core_idx == 0) {
                const auto ctl = control(local_base(sym));
                for (uint32_t i = 0; i < kLanes; ++i) {
                    if (asc_load_dev(&ctl->posted[i].value) != asc_load_dev(&ctl->consumed[i].value))
                        mask |= uint64_t{1} << (i / kSlots);
                }
            }
        }
        return mask;
    };
    const auto initial_sources = pending_sources();
    const auto loop_start = cycle();
    uint64_t half_sources = 0, first_pull = 0, last_pull = 0, first_push = 0, last_push = 0;
    uint64_t pull_issue = 0, push_issue = 0, pull_busy = 0, output_missing = 0, cq_missing = 0, loops = 0;

    uint64_t read_cq_missing = 0;
    const auto copy_row = [&](__gm__ float8_e4m3_t* src_data, __gm__ int16_t* src_sf,
                              __gm__ float8_e4m3_t* dst_data, __gm__ int16_t* dst_sf) __aicore__ {
        const uint32_t stage_idx = pull.stage_idx;
        pull.stage_idx = (pull.stage_idx + 1) % kNumPullStages;
        wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
        // Pull token data and scales
        copy_gm_to_ub(ub_pull_token[stage_idx], src_data,
                      kConfig.hidden, kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(),
                      src_sf,
                      1, kConfig.num_input_sf_pairs, kConfig.num_input_sf_pairs * sizeof(int16_t),
                      kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);

        // Stage routed inputs
        wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
        copy_ub_to_gm(dst_data,
                      ub_pull_token[stage_idx].ptr(), 1, kConfig.hidden,
                      kConfig.hidden, kWriteThroughShare);
        copy_ub_to_gm(dst_sf,
                      ub_pull_sf[stage_idx].ptr(), 1, kConfig.num_input_sf_pairs,
                      kConfig.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
        notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
    };

    const auto advance_dispatch_pull = [&]() __aicore__ {
#if AFD_DG_URMA_DISPATCH
        if constexpr (kUrmaRead) {
            // Poll without blocking epilogue or Combine. Only a complete
            // block, including both payloads from every source, can publish.
            if (reader.completed != reader.completions) {
                const uint32_t previous = reader.completed;
                const bool read_done = reader.poll() != previous;
                if (read_done) {
                    asc_sync_data_barrier(DSB_DDR);
                    publish_block_progress(layout::kDispatched, read_blocks[previous % kReadWindow]);
                } else if constexpr (kProfile) {
                    ++read_cq_missing;
                }
            }
            if (pull.pool_block_idx == num_routed_m_blocks || reader.completions - reader.completed >= kReadWindow)
                return;
        }
#endif
        if (pull.m_idx_in_block == core_idx) {
            // Reuse input rows after all Linear1 N-blocks finish
            if (pull.pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready<kWorkspace>(buffer, layout::kLinear1Ready,
                                                        num_shared_m_blocks + pull.pool_block_idx - kConfig.get_num_ring_blocks(),
                                                        kConfig.get_num_linear1_n_blocks())) {
                if constexpr (kProfile)
                    ++pull_busy;
                return;
            }

            pull.valid_m = pull.expert.advance_to(buffer, pull.pool_block_idx, &pull.expert_m_begin);
            if constexpr (width > 1) {
                const auto ends = kWorkspace.expert_src_m_end.get_ptr(
                    buffer, pull.expert.local_expert_idx * kConfig.src_m_end_gm_stride);
                #pragma unroll
                for (uint32_t m = 0; m < width - 1; ++m)
                    pull.prefix[m] = asc_load_dev(ends + m);
                if (interleaved && member_count<Group>(selection) > 1) {
                    const uint32_t rows = pull.expert.num_expert_tokens;
                    if (pull.expert_m_begin == 0) {
                        pull.src_m_stride = asc_load_dev(kWorkspace.expert_src_m_stride.get_ptr(
                            buffer, pull.expert.local_expert_idx));
                        pull.src_m_step = kNumAICores * pull.src_m_stride % rows;
                    }
                    pull.src_m_idx = static_cast<uint64_t>(pull.expert_m_begin + core_idx) * pull.src_m_stride % rows;
                }
            }
        }

        const auto pull_begin = cycle();
        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? ceil_div(BLOCK_M, kNumAICores) : kNumCommRowsPerStep) and pull.m_idx_in_block < pull.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            pull.m_idx_in_block += kNumAICores;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pull.pool_block_idx, m_idx_in_block);
            uint32_t merged_row = pull.expert_m_begin + m_idx_in_block;
            uint32_t member = 0, begin = 0;
            if constexpr (width > 1) {
                // Only permute the source. The dense GEMM row keeps its original
                // pool index and carries the selected member and TopK return address.
                if (pull.src_m_stride != 1) {
                    merged_row = pull.src_m_idx;
                    pull.src_m_idx += pull.src_m_step;
                    if (pull.src_m_idx >= pull.expert.num_expert_tokens)
                        pull.src_m_idx -= pull.expert.num_expert_tokens;
                }
                // Equal prefixes skip zero-count members, including a leading empty shard.
                #pragma unroll
                for (uint32_t m = 0; m < width - 1; ++m) {
                    if (merged_row >= pull.prefix[m]) {
                        member = m + 1;
                        begin = pull.prefix[m];
                    }
                }
            }
            const auto token_metadata = asc_load_dev(
                &inputs[member]->record[pull.expert.local_expert_idx][merged_row - begin]);
            const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
            const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;

            const auto dst_data = kWorkspace.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden);
            const auto dst_sf = kWorkspace.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs);
#if AFD_DG_URMA_DISPATCH
            if constexpr (kUrmaRead) {
                const uint32_t lane = member_lane<Group>(selection, member);
                const uint64_t base = slot_offset(lane % kSlots);
                constexpr uint32_t sf_bytes = kConfig.num_input_sf_pairs * sizeof(int16_t);
                const uint64_t row = src_token_idx;
                reader.read(lane / kSlots, base + kA.input.acts.data.offset + row * kConfig.hidden,
                    dst_data, kConfig.hidden);
                reader.read(lane / kSlots, base + kA.input.acts.sf.offset + row * sf_bytes,
                    dst_sf, sf_bytes);
            } else
#endif
            {
                const auto remote_base = sources[member];
                copy_row(kA.input.acts.data.get_ptr(remote_base, uint64_t{src_token_idx} * kConfig.hidden),
                         kA.input.acts.sf.get_ptr(remote_base, uint64_t{src_token_idx} * kConfig.num_input_sf_pairs),
                         dst_data, dst_sf);
            }

            const uint64_t combine_m_idx = kConfig.get_combine_m_idx(token_topk_idx % kConfig.num_topk, src_token_idx);

            // Copy route weights as FP32 bits while DMA runs
            asc_store_dev(kWorkspace.routed.topk_weights.template get_ptr<uint32_t>(buffer, pool_m_idx), static_cast<uint32_t>(token_metadata >> 32));
            asc_store_dev(kWorkspace.routed.src_metadata.get_ptr(buffer, pool_m_idx), static_cast<uint32_t>(combine_m_idx) | (member << 24));
        }

#if AFD_DG_URMA_DISPATCH
        if (kUrmaRead && pull.m_idx_in_block >= pull.valid_m) {
            const uint32_t block = num_shared_m_blocks + pull.pool_block_idx;
            if (reader.num_written_wqes) {
                read_blocks[reader.completions % kReadWindow] = block;
                reader.flush();
                reader.acquire();
                reader.commit();
                asc_sync_data_barrier(DSB_DDR);
            } else {
                // This core has no rows in the final partial block.
                publish_block_progress(layout::kDispatched, block);
            }
        }
#endif
        if constexpr (kProfile) {
            const auto now = cycle();
            if (!last_pull)
                first_pull = pull_begin - loop_start;
            last_pull = now - loop_start;
            pull_issue += now - pull_begin;
        }
        if (pull.m_idx_in_block >= pull.valid_m) {
            if constexpr (!kUrmaRead) {
                publish_block_progress(layout::kDispatched, num_shared_m_blocks + pull.pool_block_idx);
            }
            ++ pull.pool_block_idx;
            if constexpr (kProfile) {
                if (pull.pool_block_idx == (num_routed_m_blocks + 1) / 2)
                    half_sources = pending_sources();
            }
            pull.m_idx_in_block = core_idx;
        }
    };

    struct EpilogueState {
        sched::LinearTaskState schedule;
        sched::ExpertCursor<kWorkspace, kLowLatency> expert;
        uint32_t task_idx;
        uint32_t valid_m;
        sched::BlockPhase phase = sched::BlockPhase::kNone;
        uint32_t m_idx_in_block = 0;
        uint32_t num_completed_gemms = 0;  // Advanced by epilogue, paired with num_issued_gemms
    };
    EpilogueState epi{};

    // Process Linear1 rows or wait for Linear2 stores
    const auto advance_epilogue = [&]() __aicore__ -> void {
        if (epi.phase == sched::BlockPhase::kNone)
            epi.task_idx = sched::take_linear_task<kWorkspace, kLowLatency>(
                num_tokens, num_routed_m_blocks, epi.schedule, core_idx, epi.phase);
        if (epi.phase == sched::BlockPhase::kDone)
            return;

        // Issued tasks still need their FIX completion event
        if (epi.m_idx_in_block == 0 and asc_load_dev(num_issued_gemms_ptr) == epi.num_completed_gemms)
            return;

        constexpr bool is_shared = kHasSharedExperts;
        const bool is_linear1 = epi.phase == sched::BlockPhase::kLinear1 or epi.phase == sched::BlockPhase::kSharedLinear1;
        const uint32_t num_n_blocks = is_linear1 ? (is_shared ? kConfig.get_num_shared_linear1_n_blocks() : kConfig.get_num_linear1_n_blocks()) : kConfig.get_num_linear2_n_blocks();
        const uint32_t pool_block_idx = epi.task_idx / num_n_blocks;

        if (not is_linear1) {
            // Wait for Linear2 stores and return FIX credit
            wait_intra_block<PIPE_S, 1>(kLinear2Full, epi.num_completed_gemms % kNumEpilogueStages);
            notify_intra_block<PIPE_S, 1>(kLinear2Empty, epi.num_completed_gemms % kNumEpilogueStages);
        } else {
            // Reuse Linear2 inputs after all output N-blocks finish
            if (not is_shared and epi.m_idx_in_block == 0 and pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready<kWorkspace>(buffer, layout::kLinear2Ready,
                                                        num_shared_m_blocks + pool_block_idx - kConfig.get_num_ring_blocks(),
                                                        kConfig.get_num_linear2_n_blocks()))
                return;

            if (epi.m_idx_in_block == 0)
                epi.valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
                    epi.expert.advance_to(buffer, pool_block_idx);
            const uint32_t stage_idx = epi.m_idx_in_block / STORE_BLOCK_M;
            const uint32_t stage_m_begin = stage_idx * STORE_BLOCK_M;
            const uint32_t stage_valid_m = min(STORE_BLOCK_M, epi.valid_m - stage_m_begin);
            // Load route weights and wait for FIX
            if (not is_shared) {
                const auto route_weights = kWorkspace.routed.topk_weights.get_ptr(
                    buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M + stage_m_begin);
                wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
                copy_gm_to_ub(ub_route_weights.ptr(), route_weights, 1, stage_valid_m,
                              stage_valid_m * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                notify<PIPE_MTE2, PIPE_V>(kTopkFull);
            }
            wait_intra_block<PIPE_V, 1>(kLinear1Full, stage_idx);
            if (not is_shared)
                wait<PIPE_MTE2, PIPE_V>(kTopkFull);

            // Apply SwiGLU and quantize one epilogue stage in place
            const auto ub_input = ub_accum[stage_idx].ptr();
            const auto ub_output = reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_input);
            const auto ub_output_sf_ptr = ub_output_sf[stage_idx].ptr();
            if (is_shared) {
                vf_swiglu_quant<false, STORE_BLOCK_M>(ub_input, ub_output, ub_output_sf_ptr, nullptr, stage_valid_m, activation_clamp);
            } else {
                vf_swiglu_quant<true, STORE_BLOCK_M>(ub_input, ub_output, ub_output_sf_ptr, ub_route_weights.ptr(), stage_valid_m, activation_clamp);
            }
            epi.m_idx_in_block += stage_valid_m;

            // Finish GM stores before FIX reuses this UB stage
            if (not is_shared)
                notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
            notify<PIPE_V, PIPE_MTE3>(kQuantFull);
            wait<PIPE_V, PIPE_MTE3>(kQuantFull);

            const uint32_t n_block_idx = epi.task_idx % num_n_blocks;
            const uint64_t output_m_idx = static_cast<uint64_t>(
                is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx)) * BLOCK_M;
            const auto dst_layout = is_shared ? kWorkspace.shared_l2_acts : kWorkspace.routed.l2_acts;
            const uint32_t num_cols = num_n_blocks * (BLOCK_N / 2);
            const uint32_t num_sf_pairs = num_cols / MX_SF_DIVISOR;
            const auto dst = dst_layout.data.get_ptr(buffer,
                (output_m_idx + stage_m_begin) * num_cols + n_block_idx * (BLOCK_N / 2));
            const auto dst_sf = dst_layout.sf.get_ptr(buffer,
                output_m_idx * num_sf_pairs + n_block_idx * kNumOutputSFPairs * BLOCK_M + stage_m_begin);

            copy_ub_to_gm(dst, ub_ptr<float8_e4m3_t>(STORE_BLOCK_M, BLOCK_N / 2, ub_accum[stage_idx].addr),
                          stage_valid_m, BLOCK_N / 2, num_cols, kWriteThroughShare);
            copy_ub_to_gm(dst_sf, ub_output_sf[stage_idx],
                          kNumOutputSFPairs, stage_valid_m, BLOCK_M * sizeof(int16_t), kWriteThroughShare);
            notify_intra_block<PIPE_MTE3, 1>(kLinear1Empty, stage_idx);

            if (epi.m_idx_in_block != epi.valid_m)
                return;
            epi.m_idx_in_block = 0;
        }

        ++ epi.num_completed_gemms;

        // Shared Linear2 counts each active core once in slot 0
        if (is_linear1) {
            publish_block_progress(layout::kLinear1Ready, (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx);
        } else if (not is_shared) {
            publish_block_progress(layout::kLinear2Ready, num_shared_m_blocks + pool_block_idx);
        } else {
            const uint32_t local_n = num_n_blocks / kNumLocalityDomains;
            const uint32_t local_task_idx = pool_block_idx * local_n + (epi.task_idx % num_n_blocks) % local_n;
            if (local_task_idx + kNumAICoresPerDomain >= num_shared_m_blocks * local_n)
                publish_block_progress(layout::kLinear2Ready, 0);
        }
        epi.phase = sched::BlockPhase::kNone;
    };

    struct CombinePushState {
        sched::ExpertCursor<kWorkspace, kLowLatency> expert;
        uint32_t stage_idx = 0;
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
        uint32_t retired_blocks = 0;
    };
    CombinePushState push{.m_idx_in_block = core_idx};

    // Send BF16 rows
    const auto advance_combine_push = [&]() __aicore__ {
#if AFD_DG_URMA_COMBINE
        // A pending checkpoint holds its output rows until every destination completes.
        if (writer.outstanding()) {
            const bool write_done = writer.poll();
            if (write_done) {
                asc_sync_data_barrier(DSB_DDR);
                push.retired_blocks = min(push.retired_blocks + kNumCompletionMBlocks, num_routed_m_blocks);
                publish_block_progress(layout::kCombineSent, push.retired_blocks - 1);
            } else {
                if constexpr (kProfile)
                    ++cq_missing;
                return;
            }
        }
#endif
        if (push.pool_block_idx == num_routed_m_blocks or (push.m_idx_in_block == core_idx and
                not comm::is_block_ready<kWorkspace>(buffer, layout::kLinear2Ready,
                                                    num_shared_m_blocks + push.pool_block_idx,
                                                    kConfig.get_num_linear2_n_blocks()))) {
            if constexpr (kProfile)
                output_missing += push.pool_block_idx < num_routed_m_blocks;
            return;
        }

        const auto push_begin = cycle();
        const uint32_t pool_block_idx = push.pool_block_idx;
        if (push.m_idx_in_block == core_idx)
            push.valid_m = push.expert.advance_to(buffer, pool_block_idx);
        const auto src_metadata_base = kWorkspace.routed.src_metadata.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
        const auto src_block = routed_output + kConfig.get_ring_m_idx(pool_block_idx) * kConfig.hidden;

        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? 1u : kNumCommRowsPerStep) and push.m_idx_in_block < push.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = push.m_idx_in_block;
            push.m_idx_in_block += kNumAICores;
            const uint32_t combine_metadata = asc_load_dev(src_metadata_base + m_idx_in_block);
            const uint32_t combine_m_idx = combine_metadata & 0x00ffffffu;
            const auto src = src_block + m_idx_in_block * kConfig.hidden;

#if AFD_DG_URMA_COMBINE
            // URMA needs a registered peer-relative offset, not a UBMEM VA.
            const uint32_t lane = member_lane<Group>(selection, combine_metadata >> 24);
            constexpr uint32_t row_bytes = kHidden * sizeof(bfloat16_t);
            const uint64_t dst_offset = slot_offset(lane % kSlots) + kA.combine_input.offset +
                                        static_cast<uint64_t>(combine_m_idx) * row_bytes;
            writer.write(lane / kSlots, dst_offset, src, row_bytes);
#else
            const uint32_t stage_idx = push.stage_idx;
            if (++ push.stage_idx == num_push_stages)
                push.stage_idx = 0;
            // Load a BF16 output row
            asc_lock(PIPE_MTE2, stage_idx);
            copy_gm_to_ub(ub_push_token[stage_idx], src,
                          kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
            asc_unlock(PIPE_MTE2, stage_idx);

            const auto dst = kA.combine_input.get_ptr(width == 1 ? sources[0] : sources[combine_metadata >> 24], static_cast<uint64_t>(combine_m_idx) * kHidden);

            // Push the BF16 row to its source rank through the mapped UBMEM address
            asc_lock(PIPE_MTE3, stage_idx);
            copy_ub_to_gm(dst, ub_push_token[stage_idx].ptr(), 1, kConfig.hidden,
                          kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            asc_unlock(PIPE_MTE3, stage_idx);
#endif
        }

        if (push.m_idx_in_block >= push.valid_m) {
            push.m_idx_in_block = core_idx;
            ++ push.pool_block_idx;

            const bool checkpoint = (!kLowLatency || num_routed_m_blocks > kConfig.get_num_ring_blocks()) &&
                                    (push.pool_block_idx % kNumCompletionMBlocks == 0 ||
                                     (!kLowLatency && push.pool_block_idx == num_routed_m_blocks));
#if AFD_DG_URMA_COMBINE
            static_assert(!kLowLatency && !kHasSharedExperts);
            if (writer.flush(checkpoint)) {
                push.retired_blocks = push.pool_block_idx;
                publish_block_progress(layout::kCombineSent, push.retired_blocks - 1);
            }
            // The single stage's MTE3 -> S credit retires all SQ stores before the doorbell.
            writer.acquire();
            writer.commit();
            asc_sync_data_barrier(DSB_DDR);
#else
            if (checkpoint) {
                publish_block_progress(layout::kCombineSent, num_shared_m_blocks + push.pool_block_idx - 1);
            }
#endif
        }
        if constexpr (kProfile) {
            const auto now = cycle();
            if (!last_push)
                first_push = push_begin - loop_start;
            last_push = now - loop_start;
            push_issue += now - push_begin;
        }
    };

#if AFD_DG_EARLY_REDUCE
    // Only core 0 advertises intermediate progress. Never stall a writer on a
    // checkpoint. The normal done ticket covers short claims and the tail.
    uint32_t next_end = kNumCompletionMBlocks;
    sched::ExpertCursor<kWorkspace, kLowLatency> returned{};
    const auto advance_return_prefix = [&]() __aicore__ {
#if AFD_DG_URMA_COMBINE
        const auto local_end = push.retired_blocks;
#else
        const auto local_end = push.pool_block_idx;
#endif
        if (core_idx != 0 || next_end >= num_routed_m_blocks || local_end < next_end)
            return;
        if (!comm::is_block_ready<kWorkspace>(buffer, layout::kCombineSent, next_end - 1, kNumAICores))
            return;
        // Block next_end is the first unconfirmed block. Its expert may
        // straddle the checkpoint, so exclude the entire expert.
        const uint32_t previous = returned.local_expert_idx;
        returned.advance_to(buffer, next_end);
        next_end += kNumCompletionMBlocks;
        if (returned.local_expert_idx == previous || !returned.local_expert_idx) {
            return;
        }
        asc_sync_data_barrier(DSB_DDR);
        const auto ctl = control(local_base(sym));
        for (uint32_t m = 0; m < member_count<Group>(selection); ++m) {
            const uint32_t lane = member_lane<Group>(selection, m);
            const auto original = asc_load_dev(&ctl->consumed[lane].value);
            const auto dst = peer(sym, lane / kSlots) + slot_offset(lane % kSlots);
            asc_store_dev(kA.combine_ready_prefix.get_ptr(dst, rank_idx - kAttention),
                          expert_prefix(original, returned.local_expert_idx));
        }
    };
#endif

    comm::wait_until([&]() __aicore__ {
        if constexpr (kProfile)
            ++loops;
        advance_epilogue();
#if AFD_DG_URMA_DISPATCH
        if (pull.pool_block_idx < num_routed_m_blocks || (kUrmaRead && reader.completed != reader.completions))
            advance_dispatch_pull();
#else
        if (pull.pool_block_idx < num_routed_m_blocks)
            advance_dispatch_pull();
#endif
        advance_combine_push();
#if AFD_DG_EARLY_REDUCE
        advance_return_prefix();
#endif
#if AFD_DG_URMA_DISPATCH
        if (pull.pool_block_idx != num_routed_m_blocks || (kUrmaRead && reader.completed != reader.completions))
            return false;
#endif
#if AFD_DG_URMA_COMBINE
        if (push.retired_blocks != num_routed_m_blocks)
            return false;
#endif
        return epi.phase == sched::BlockPhase::kDone && push.pool_block_idx == num_routed_m_blocks;
    }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
    const auto loop_end = cycle();
    // All AIV1s retire MTE stores or URMA completions before core zero publishes done.
    if (core_idx == 0 && num_routed_m_blocks)
        comm::wait_for_block<kWorkspace>(buffer, rank_idx, layout::kCombineSent, num_routed_m_blocks - 1, kNumAICores);
    if constexpr (kProfile) {
        if (core_idx == 0) {
            const auto drained = cycle();
            const auto final_sources = pending_sources();
            asc_store_dev(profile + 8, static_cast<uint64_t>(num_routed_m_blocks));
            asc_store_dev(profile + 9, first_pull);
            asc_store_dev(profile + 10, last_pull);
            asc_store_dev(profile + 11, first_push);
            asc_store_dev(profile + 12, last_push);
            asc_store_dev(profile + 13, loop_end - loop_start);
            asc_store_dev(profile + 14, drained - loop_end);
            asc_store_dev(profile + 15, initial_sources);
            asc_store_dev(profile + 16, half_sources);
            asc_store_dev(profile + 17, final_sources);
            asc_store_dev(profile + 18, pull_issue);
            asc_store_dev(profile + 19, push_issue);
            asc_store_dev(profile + 20, pull_busy);
            asc_store_dev(profile + 21, output_missing);
            asc_store_dev(profile + 22, cq_missing);
            asc_store_dev(profile + 23, loops);
            asc_store_dev(profile + 29, read_cq_missing);
            asc_store_dev(profile + 30, uint64_t{0});
            asc_store_dev(profile + 31, uint64_t{0});
        }
    }
}

// Alternate domains while assigning the primary budget. With 16 primary
// readers, cores 0..7 and 16..23 use pathMode 1, the rest use pathMode 2.
__aicore__ inline bool mte_mesh_reader(uint32_t core, uint32_t mesh_aivs) {
    static_assert(kNumLocalityDomains == 2 && kNumAICores == 2 * kNumAICoresPerDomain);
    const auto domain = core / kNumAICoresPerDomain;
    return (core % kNumAICoresPerDomain) * kNumLocalityDomains + domain < mesh_aivs;
}

// The transport is common to every reader in this launch. Only its
// endpoint or UB_MEM mapping varies with the AIV1 index.
template <uint32_t CP, bool DirectWrite>
__aicore__ inline void run_reader(GM buffer, uint32_t count, layout::SymBuffer sym, float clamp,
                               uint32_t core, uint32_t selection, uint32_t interleaved, uint64_t step,
                               __gm__ void* channels, __gm__ void* writes, __gm__ uint64_t* profile,
                               __gm__ void* routes, uint32_t mesh_aivs) {
#if AFD_DG_URMA_MESH
    if (core < mesh_aivs) {
        aiv1_epilogue_comm<CP, false, true, DirectWrite>(
            buffer, count, sym.rank_idx, clamp, core, sym, selection, interleaved, step, channels, writes, profile, routes);
        return;
    }
#endif
#if !AFD_DG_URMA_DISPATCH
    if (routes && !mte_mesh_reader(core, mesh_aivs))
        routes = static_cast<__gm__ uint64_t*>(routes) + kAttention;
#endif
    aiv1_epilogue_comm<CP, false, false, DirectWrite>(
        buffer, count, sym.rank_idx, clamp, core, sym, selection, interleaved, step, channels, writes, profile, routes);
}

// Read and write routing are independent. Keep the original evenly spaced
// P1 writers when Mesh is disabled and stripe the remaining writers otherwise.
template <uint32_t CP>
__aicore__ inline void run_aiv1(GM buffer, uint32_t count, layout::SymBuffer sym, float clamp,
                                uint32_t core, uint32_t selection, uint32_t interleaved, uint64_t step,
                                __gm__ void* channels, __gm__ void* p1, __gm__ uint64_t* profile,
                                __gm__ void* routes, __gm__ void* write_routes, uint32_t mesh_aivs,
                                uint32_t p1_aivs, uint32_t p1_readers, uint32_t mesh_writers) {
    auto reads = core >= mesh_aivs && core < mesh_aivs + p1_readers ? p1 : channels;
#if AFD_DG_URMA_MESH_WRITE
    if (core < mesh_writers) {
        run_reader<CP, true>(buffer, count, sym, clamp, core, selection, interleaved, step,
                             reads, write_routes, profile, routes, mesh_aivs);
        return;
    }
#endif
    const uint32_t local = core - mesh_writers;
    // A full-Mesh write split has already returned. Keep the original
    // constant divisor for kernels without a Mesh write path.
    const uint32_t n = AFD_DG_URMA_MESH_WRITE ? kNumAICores - mesh_writers : kNumAICores;
    const bool use_p1 = p1_aivs && (local + 1) * p1_aivs / n != local * p1_aivs / n;
    run_reader<CP, false>(buffer, count, sym, clamp, core, selection, interleaved, step,
                          reads, use_p1 ? p1 : channels, profile, routes, mesh_aivs);
}

template <uint32_t CP>
__global__ __mix__(1, 2) void async_mega_ffn_impl(layout::SymBuffer sym, __gm__ uint64_t* table,
                                                 uint32_t layers, uint64_t step, float clamp,
                                                 __gm__ uint32_t* receipt, uint32_t merge_limit,
                                                 uint32_t interleaved, __gm__ void* channels, __gm__ void* p1_channels, __gm__ void* dispatch_routes,
                                                 __gm__ void* write_routes, uint32_t mesh_aivs, uint32_t p1_aivs,
                                                 uint32_t p1_readers, uint32_t mesh_writers, __gm__ uint64_t* profile) {
    static_assert(CP == 1 || CP == 2 || CP == 4);
    asc_init();
    const auto core = static_cast<uint32_t>(block_idx);
    const auto base = local_base(sym);
    const auto ctl = control(base);
    const uint32_t owner = sym.rank_idx - kAttention;
    if ASCEND_IS_AIC {
        if (core == 0)
            claim<CP>(ctl, base, step, receipt, owner, layers, merge_limit, interleaved, profile);
    }
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(&ctl->claim_step.value) == step;
    }, [&]() __aicore__ { comm::print_local_timeout(sym.rank_idx); });
    asc_sync_data_barrier(DSB_DDR);
    const uint64_t tag = asc_load_dev(&ctl->selected);
    if (!tag)
        return;
    const uint32_t selection = asc_load_dev(&ctl->lane);
    const auto buffer = base + kStart;
    const uint32_t count = rows(tag);
    const auto p = table + layer(tag) * 4;
    const layout::Weights weights{load_pair(p), load_pair(p + 2), {}, {}};
    if ASCEND_IS_AIC {
        aic_gemm_pipeline<kF<CP>, false>(buffer, count, sym.rank_idx, weights, core, profile);
        return;
    }
    if (asc_get_sub_block_id() == 0) {
        const auto blocks = asc_load_dev(kF<CP>.routed_m_block_count.get_ptr(buffer));
        const auto start = cycle();
        aiv0_weight_pipeline<kF<CP>, false>(buffer, count, blocks, weights, core);
        if constexpr (kProfile) {
            if (core == 0) {
                asc_store_dev(profile + 24, cycle() - start);
                uint64_t mask = 0;
                for (uint32_t m = 0; m < member_count<CP>(selection); ++m)
                    mask |= uint64_t{1} << (member_lane<CP>(selection, m) / kSlots);
                asc_store_dev(profile + 25, mask);
                asc_store_dev(profile + 26, static_cast<uint64_t>(count));
                asc_store_dev(profile + 27, static_cast<uint64_t>(layer(tag)));
                asc_store_dev(profile + 28, static_cast<uint64_t>(member_count<CP>(selection)));
                // AIV1 owns words 29 onward, including zero counters on MTE.
            }
        }
    } else {
        run_aiv1<CP>(buffer, count, sym, clamp, core, selection, interleaved, step,
                                     channels, p1_channels, profile, dispatch_routes, write_routes,
                                     mesh_aivs, p1_aivs, p1_readers, mesh_writers);
        if (core == 0) {
            // Input reads and writes to all selected peers have retired. Return each
            // member's original tag, never its group's total or a newer posted tag.
            asc_sync_data_barrier(DSB_DDR);
            for (uint32_t m = 0; m < member_count<CP>(selection); ++m) {
                const uint32_t src = member_lane<CP>(selection, m);
                const auto source = peer(sym, src / kSlots);
                const uint64_t member_tag = kSources<CP> == 1 ? tag : asc_load_dev(&ctl->consumed[src].value);
                asc_store_dev(&control(source)->done[src % kSlots][owner].value, member_tag);
            }
            asc_sync_data_barrier(DSB_DDR);
        }
    }
    asc_sync_block_arrive(PIPE_MTE3, kCleanupReadyID);
}

} // namespace deep_gemm::mega_moe::async_mega_ffn
