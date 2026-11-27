/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Provide shared gmm common definitions for split Mega execution.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef MEGA_DISPATCH_SEND_GMM_COMMON_H
#define MEGA_DISPATCH_SEND_GMM_COMMON_H

#include "kernel_operator.h"
#include "tensor_api/tensor.h"
#include "atten_send_constants.h"
#include "atten_send_types.h"
#include "atten_send_utils.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
// ### PATCH START: AFD merged source layout
#include "../blaze/gemm/block/afd_async_atten_send_block_scheduler_swizzle.h"
// ### PATCH END: AFD merged source layout
// ### PATCH START: AFD merged source layout
#include "../blaze/gemm/block/afd_async_atten_send_block_mmad_mx_fp8fp4.h"
// ### PATCH END: AFD merged source layout
// ### PATCH START: AFD merged source layout
#include "../blaze/prologue/afd_async_atten_send_block_prologue_mx_fp8fp4.h"
// ### PATCH END: AFD merged source layout

namespace MegaDispatchSendImpl {

using namespace AscendC;

namespace GmmKernel {

constexpr uint32_t L1_TILE_K = 256U;
constexpr uint32_t SCALE_K_L1_RATE = 2U;

using BlockScheduler = typename Blaze::Gemm::Block::BlockSchedulerSwizzle<3, 0>; // 3: SwizzleOffset

// Select the BlockMmad implementation for the dtype path.
template <bool IsA8W4, typename C>
struct BlockMmadSelector;

template <typename C>
struct BlockMmadSelector<false, C> {
    using type =
        Blaze::Gemm::Block::BlockMmad<typename C::DispatchPolicy, typename C::ElementAType, typename C::LayoutA,
                                      typename C::ElementBType, typename C::LayoutB, typename C::ElementCType,
                                      typename C::LayoutC, typename C::BiasType, typename C::LayoutBias>;
};

template <typename C>
struct BlockMmadSelector<true, C> {
    using type =
        Blaze::Gemm::Block::BlockMmad<typename C::DispatchPolicy,
                                      AscendC::Std::tuple<typename C::ElementAType, typename C::ElementMxScaleAType>,
                                      AscendC::Std::tuple<typename C::MakeLayoutA, typename C::MakeLayoutScaleA>,
                                      AscendC::Std::tuple<typename C::ElementBType, typename C::ElementMxScaleBType>,
                                      AscendC::Std::tuple<typename C::MakeLayoutB, typename C::MakeLayoutScaleB>,
                                      typename C::ElementCType, typename C::MakeLayoutC, void, void>;
};

// Collect types, shapes and layouts shared by GMM1/GMM2 across quantization paths.
template <bool IsA8W4, uint8_t CombineQuantMode, typename ElementA, typename ElementB, typename ElementC,
          typename ElementMxScaleA, typename ElementMxScaleB, bool IsWeightNZ = false, bool TopkWeightsPrefetch = false,
          bool IsShared = false, bool IsLayered = false, bool IsGmm1Interleaved = false, bool IsWaveFlagGrained = false>
struct Config {
    static constexpr bool IS_SHARED = IsShared;
    static constexpr bool IS_WEIGHT_NZ = IsWeightNZ;
    static constexpr bool TOPK_WEIGHTS_PREFETCH = TopkWeightsPrefetch;
    using ElementAType = ElementA;
    using ElementBType = ElementB;
    using ElementCType = ElementC;
    using ElementMxScaleAType = ElementMxScaleA;
    using ElementMxScaleBType = ElementMxScaleB;
    using BiasType = float;

    static constexpr uint32_t C0_SIZE_A = AuxGetC0Size<ElementA>();
    static constexpr uint32_t C0_SIZE_C = AuxGetC0Size<ElementC>();
    static constexpr uint32_t C0_SIZE_SCALE = 2U;
    static constexpr uint32_t C0_SIZE_B = IsA8W4 ? 32U : AuxGetC0Size<ElementB>();
    static constexpr uint32_t C0_SIZE_BIAS = AuxGetC0Size<BiasType>();

    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using LayoutScaleA = asc::te::scalea_nd_layout_ptn;
    using LayoutScaleB = asc::te::scaleb_dn_layout_ptn;

    using LayoutBias = asc::te::nd_ext_layout_ptn;
    using DispatchPolicy =
        Std::conditional_t<IsA8W4, Blaze::Gemm::MatmulMxFp8Fp4DynamicKL1TailResplit, Blaze::Gemm::MatmulWithScaleMx<>>;
    using LayoutB =
        Std::conditional_t<IsA8W4, asc::te::zn_layout_ptn,
                           Std::conditional_t<IsWeightNZ, asc::te::zn_layout_ptn, asc::te::dn_ext_layout_ptn>>;

    using MakeLayoutA = asc::te::frame_layout_format<LayoutA, Std::Int<C0_SIZE_A>>;
    using MakeLayoutB = asc::te::frame_layout_format<LayoutB, Std::Int<C0_SIZE_B>>;
    using MakeLayoutScaleA = asc::te::frame_layout_format<LayoutScaleA, Std::Int<C0_SIZE_SCALE>>;
    using MakeLayoutScaleB = asc::te::frame_layout_format<LayoutScaleB, Std::Int<C0_SIZE_SCALE>>;
    using MakeLayoutC = asc::te::frame_layout_format<LayoutC, Std::Int<C0_SIZE_C>>;
    using MakeLayoutBias = asc::te::frame_layout_format<LayoutBias, Std::Int<C0_SIZE_BIAS>>;

    using ProblemShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using LayoutAType = decltype(MakeLayoutA{}(uint32_t{}, uint32_t{}));
    using LayoutBType = decltype(MakeLayoutB{}(uint32_t{}, uint32_t{}));
    using LayoutScaleAType = decltype(MakeLayoutScaleA{}(uint32_t{}, uint32_t{}));
    using LayoutScaleBType = decltype(MakeLayoutScaleB{}(uint32_t{}, uint32_t{}));
    using LayoutCType = decltype(MakeLayoutC{}(uint32_t{}, uint32_t{}));
    using LayoutBiasType = decltype(MakeLayoutBias{}(uint32_t{}, uint32_t{}));

    using BlockMmad = typename BlockMmadSelector<IsA8W4, Config>::type;
    using BlockPrologue =
        Std::conditional_t<IsA8W4, Blaze::Gemm::Prologue::BlockPrologue<DispatchPolicy, ElementA, ElementB>, void>;

    static __aicore__ inline typename BlockMmad::L1Params MakeL1Params(uint64_t kL1, uint64_t scaleKL1)
    {
        if constexpr (IsA8W4) {
            return typename BlockMmad::L1Params{.kL1 = kL1, .scaleKL1 = scaleKL1};
        } else {
            return typename BlockMmad::L1Params{.kL1 = kL1, .scaleKL1 = scaleKL1, .l1BufNum = 2};
        }
    }

    static __aicore__ inline typename BlockMmad::L1Params DefaultL1Params()
    {
        if constexpr (IsA8W4) {
            return MakeL1Params(L1_TILE_K, Blaze::Gemm::MX_FP8FP4_SCALE_K_L1_SIZE);
        } else {
            return MakeL1Params(L1_TILE_K, L1_TILE_K * SCALE_K_L1_RATE);
        }
    }

    // The outer scheduler retains 256 x 256 tiles; this config controls only BlockMmad's inner blocks and L1 windows.
    struct BlockMmadTilingConfig {
        uint32_t tileM;
        uint32_t tileN;
        typename BlockMmad::L1Params l1Params;
    };

    static __aicore__ inline BlockMmadTilingConfig MakeBaselineBlockMmadTilingConfig(uint32_t tileM)
    {
        return BlockMmadTilingConfig{tileM, L1_TILE_N, DefaultL1Params()};
    }

    /*
     * Capacity model (storage relationships only, not BlockMmad's physical address order):
     *
     * +----------------------------------------+----------------------------------------+
     * | buffer 0: A(kL1) + B(kL1)             | buffer 1: A(kL1) + B(kL1)             |
     * |           + scaleA/B(scaleKL1) + free |           + scaleA/B(scaleKL1) + free |
     * +----------------------------------------+----------------------------------------+
     * |<-------------- halfL1Size ------------>|<-------------- halfL1Size ------------>|
     *
     * K-axis coverage:
     * A/B data: |--- kL1 ---|--- kL1 ---|--- kL1 ---| ... | tail |
     * MX scale: |<------------ scaleKL1 ------------>| ... | tail |
     *                         scaleKL1 = scaleFactor * kL1
     *
     * Beyond A/B data, use the remaining half-L1 capacity to maximize scaleFactor and reduce MX scale transfers.
     * Exclude K tails from reusable full windows to avoid scaleKL1 exceeding K and reading tail scales inside a large window.
     */
    static __aicore__ inline typename BlockMmad::L1Params CalcAdaptiveL1Params(uint32_t blockM, uint32_t blockN,
                                                                               uint32_t k)
    {
        constexpr uint64_t halfL1Size = AscendC::TOTAL_L1_SIZE / 2U;
        constexpr uint64_t scaleGroupK = 64U;
        constexpr uint64_t scaleBytesPerGroup = MXFP_MULTI_BASE_SIZE;
        constexpr uint64_t scaleTransferBytes = 64U * 1024U;
        constexpr uint64_t maxScaleFactor = 127U;
        constexpr uint64_t maxKL1Units = 2U;
        constexpr uint64_t aElementsPerByte = Blaze::Gemm::IsFp4<ElementA>() ? 2U : 1U;
        constexpr uint64_t bElementsPerByte = Blaze::Gemm::IsFp4<ElementB>() ? 2U : 1U;

        const uint64_t blockM64 = blockM;
        const uint64_t blockN64 = blockN;
        /*
         * First compute bytes for a base K=256 window. Only kL1=256/512 are allowed; 256 is divisible by both
         * the FP4 packing factor and MX scale group size, so a K=512 window occupies exactly twice the base capacity.
         */
        const uint64_t dataBytesPerUnit = Ops::Base::CeilDiv(blockM64 * L1_TILE_K, aElementsPerByte) +
                                          Ops::Base::CeilDiv(blockN64 * L1_TILE_K, bElementsPerByte);
        const uint64_t scaleKBytesPerUnit =
            Ops::Base::CeilDiv(static_cast<uint64_t>(L1_TILE_K), scaleGroupK) * scaleBytesPerGroup;
        const uint64_t scaleABytesPerUnit = blockM64 * scaleKBytesPerUnit;
        const uint64_t scaleBBytesPerUnit = blockN64 * scaleKBytesPerUnit;
        const uint64_t scaleBytesPerUnit = scaleABytesPerUnit + scaleBBytesPerUnit;

        /*
         * For K>256, select K=512 if two base A/B windows plus at least one scale window fit in half of L1
         * and each side's scale transfer stays within 64 KiB; otherwise use K=256.
         */
        const uint64_t doubleDataBytes = dataBytesPerUnit * maxKL1Units;
        const uint64_t doubleScaleABytes = scaleABytesPerUnit * maxKL1Units;
        const uint64_t doubleScaleBBytes = scaleBBytesPerUnit * maxKL1Units;
        const uint64_t doubleScaleBytes = scaleBytesPerUnit * maxKL1Units;
        const bool canUseDoubleKL1 = doubleDataBytes + doubleScaleBytes <= halfL1Size &&
                                     doubleScaleABytes <= scaleTransferBytes && doubleScaleBBytes <= scaleTransferBytes;
        const uint64_t kL1Units = canUseDoubleKL1 ? maxKL1Units : 1U;
        const uint64_t kL1 = static_cast<uint64_t>(L1_TILE_K) * kL1Units;
        const uint64_t dataBytes = dataBytesPerUnit * kL1Units;
        const uint64_t scaleABytes = scaleABytesPerUnit * kL1Units;
        const uint64_t scaleBBytes = scaleBBytesPerUnit * kL1Units;
        const uint64_t scaleBytes = scaleBytesPerUnit * kL1Units;

        /*
         * scaleFactor = min(floor((halfL1Size - dataBytes) / scaleBytes),
         *                   floor(64 KiB / scaleABytes), floor(64 KiB / scaleBBytes),
         *                   max(1, floor(K / kL1)), 127)
         * Use floor, not ceil, for the K bound: a short tail must start at the beginning of the next scale-transfer
         * window rather than reuse the end of the preceding scaleKL1 window.
         */
        uint64_t scaleFactor = (halfL1Size - dataBytes) / scaleBytes;
        const uint64_t scaleFactorByA = scaleTransferBytes / scaleABytes;
        const uint64_t scaleFactorByB = scaleTransferBytes / scaleBBytes;
        const uint64_t fullKWindowCount = static_cast<uint64_t>(k) / kL1;
        const uint64_t scaleFactorByK = fullKWindowCount == 0U ? 1U : fullKWindowCount;
        scaleFactor = Blaze::Gemm::Min(scaleFactor, scaleFactorByA);
        scaleFactor = Blaze::Gemm::Min(scaleFactor, scaleFactorByB);
        scaleFactor = Blaze::Gemm::Min(scaleFactor, scaleFactorByK);
        scaleFactor = Blaze::Gemm::Min(scaleFactor, maxScaleFactor);
        return MakeL1Params(kL1, scaleFactor * kL1);
    }

    static __aicore__ inline BlockMmadTilingConfig MakeAdaptiveBlockMmadTilingConfig(uint32_t m, uint32_t k)
    {
        constexpr uint32_t blockMAlign = 16U;
        // blockM bounds BlockMmad capacity; MMAD uses actualShape's valid M without computing padded rows.
        const uint32_t blockM = Ops::Base::CeilAlign(m, blockMAlign);
        return BlockMmadTilingConfig{blockM, L1_TILE_N, CalcAdaptiveL1Params(blockM, L1_TILE_N, k)};
    }

    static __aicore__ inline BlockMmadTilingConfig SelectBlockMmadTilingConfig(uint32_t m, uint32_t k, uint32_t tileM)
    {
        BlockMmadTilingConfig baselineConfig = MakeBaselineBlockMmadTilingConfig(tileM);
        if (m == 0U || m >= tileM) {
            return baselineConfig;
        }

        if constexpr (IsA8W4) {
            /*
             * kL1=0 makes BlockMmad and the AIV prologue choose kbL1 by the same rule using actual tile M/N;
             * BlockMmad independently selects kaL1. Scales use the specialized fixed K=4096 window.
             */
            return BlockMmadTilingConfig{
                tileM, L1_TILE_N,
                typename BlockMmad::L1Params{.kL1 = 0U, .scaleKL1 = Blaze::Gemm::MX_FP8FP4_SCALE_K_L1_SIZE}};
        }

        if constexpr (g_coreType == AscendC::AIC) {
            // For K<=256 every configuration transfers once; keep the baseline to avoid a redundant Init.
            if (k <= L1_TILE_K) {
                return baselineConfig;
            }

            BlockMmadTilingConfig adaptiveConfig = MakeAdaptiveBlockMmadTilingConfig(m, k);
            // When K=512 is available, it always reduces A/B K-transfer rounds relative to K=256.
            if (adaptiveConfig.l1Params.kL1 > baselineConfig.l1Params.kL1) {
                return adaptiveConfig;
            }

            // If kL1 cannot grow, use a dynamic configuration only when a larger scale window reduces transfer rounds.
            const uint64_t adaptiveScaleLoops =
                Ops::Base::CeilDiv(static_cast<uint64_t>(k), adaptiveConfig.l1Params.scaleKL1);
            const uint64_t baselineScaleLoops =
                Ops::Base::CeilDiv(static_cast<uint64_t>(k), baselineConfig.l1Params.scaleKL1);
            return adaptiveScaleLoops < baselineScaleLoops ? adaptiveConfig : baselineConfig;
        }
        return baselineConfig;
    }

    struct ProblemConfig {
        using KernelConfig = Config;
        static constexpr bool SOURCE_GMM1_INTERLEAVED = IsGmm1Interleaved;
        static constexpr bool IS_WAVE_FLAG_GRAINED = IsWaveFlagGrained;

        uint32_t m = 0;
        uint32_t n = 0;
        uint32_t k = 0;
        uint32_t outputN = 0;
        uint32_t schedulerN = 0;
        uint32_t blockNum = 0;
        uint32_t blockIdx = 0;
        uint32_t scaleK = 0;
        uint32_t tileM = 0;
        uint32_t activationTileM = L1_TILE_M_256;
        BlockMmadTilingConfig blockMmadTiling{};
    };

    struct LayoutBundle {
        LayoutAType a;
        LayoutBType b;
        LayoutScaleAType scaleA;
        LayoutScaleBType scaleB;
        LayoutCType c;
        LayoutBiasType bias;
    };

    __aicore__ static inline void FinalizeProblemConfig(ProblemConfig &config, const BlockJobContext &blockJob,
                                                        uint32_t gmm1TileM)
    {
        config.blockNum = blockJob.totalJobs;
        config.blockIdx = blockJob.jobIndex;
        config.scaleK = CeilDiv(config.k, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        config.activationTileM = TopkWeightsPrefetch ? L1_TILE_M_128 : gmm1TileM;
        config.blockMmadTiling = SelectBlockMmadTilingConfig(config.m, config.k, config.tileM);
    }

    __aicore__ static inline ProblemConfig BuildGmm1ProblemConfig(const ProblemShape &problemShape,
                                                                  const BlockJobContext &blockJob, uint32_t gmm1TileM)
    {
        ProblemConfig config;
        config.m = Get<M_VALUE>(problemShape);
        config.n = Get<N_VALUE>(problemShape);
        config.k = Get<K_VALUE>(problemShape);
        config.outputN = config.n / ACTIVATION_N_HALF;
        config.schedulerN = IsGmm1Interleaved ? config.n : config.outputN;
        config.tileM = gmm1TileM;
        FinalizeProblemConfig(config, blockJob, gmm1TileM);
        return config;
    }

    __aicore__ static inline ProblemConfig BuildGmm2ProblemConfig(const ProblemShape &problemShape,
                                                                  const BlockJobContext &blockJob, uint32_t gmm1TileM)
    {
        ProblemConfig config;
        config.m = Get<M_VALUE>(problemShape);
        config.n = Get<K_VALUE>(problemShape);
        config.k = Get<N_VALUE>(problemShape) / ACTIVATION_N_HALF;
        config.outputN = config.n;
        config.schedulerN = config.outputN;
        config.tileM = L1_TILE_M_256;
        FinalizeProblemConfig(config, blockJob, gmm1TileM);
        return config;
    }

    __aicore__ static inline LayoutBundle BuildLayouts(const ProblemConfig &config)
    {
        LayoutBundle layouts;
        layouts.a = MakeLayoutA{}(config.m, config.k);
        layouts.b = MakeLayoutB{}(config.k, config.n);
        layouts.scaleA = MakeLayoutScaleA{}(config.m, config.scaleK);
        layouts.scaleB = MakeLayoutScaleB{}(config.scaleK, config.n);
        layouts.c = MakeLayoutC{}(config.m, config.n);
        layouts.bias = MakeLayoutBias{}(1U, config.n);
        return layouts;
    }
};

// Describe all variable BlockMmad::Init parameters together rather than storing/comparing separate Context fields.
// Generic MX BlockMmad fixes l1BufNum at 2; A8W4 L1Params has no such field, so omit it from runtime state.
struct BlockMmadInitConfig {
    uint32_t problemK = 0U;
    uint32_t tileM = 0U;
    uint32_t tileN = 0U;
    uint64_t kL1 = 0U;
    uint64_t scaleKL1 = 0U;

    __aicore__ inline bool operator!=(const BlockMmadInitConfig &other) const
    {
        return problemK != other.problemK || tileM != other.tileM || tileN != other.tileN || kL1 != other.kL1 ||
               scaleKL1 != other.scaleKL1;
    }
};

// Wave execution may retain one BlockMmad; the generic path reuses this structure for consistent initialization.
template <typename BlockMmad>
struct BlockMmadContext {
    BlockMmad blockMmad;
    BlockMmadInitConfig initConfig{};
    bool initialized = false;
};

// Refresh only when Init-consumed parameters change; each MMAD call supplies the problem's actual M/N.
template <typename MmadContext, typename ProblemConfig>
__aicore__ inline void InitBlockMmad(MmadContext &context, const ProblemConfig &config)
{
    using BlockMmad = decltype(context.blockMmad);
    const auto &tilingConfig = config.blockMmadTiling;
    const BlockMmadInitConfig requestedConfig{config.k, tilingConfig.tileM, tilingConfig.tileN,
                                              tilingConfig.l1Params.kL1, tilingConfig.l1Params.scaleKL1};
    if (!context.initialized || context.initConfig != requestedConfig) {
        typename BlockMmad::BlockShape l0TileShape{tilingConfig.tileM, tilingConfig.tileN, L0_TILE_K, 0};
        typename BlockMmad::ProblemShape matmulShape{config.m, config.n, config.k, 0};
        constexpr bool enableL0CPingPong = false;
        context.blockMmad.Init(matmulShape, l0TileShape, tilingConfig.l1Params, false, enableL0CPingPong);
        context.initConfig = requestedConfig;
        context.initialized = true;
    }
}

/*
 * CACHE_MODE_DISABLE prevents L2 fills and is suitable only for data that subsequent work will not reuse.
 * The problem must cover a complete expert in one M tile so later M tiles or waves never reread B/scaleB.
 * Keep normal L2 caching for hot experts split across multiple waves.
 * B and scaleB have different physical row strides; check their 128B cache-line alignment independently.
 */
template <bool IsWeightNz, typename MatmulConfig, typename TensorB, typename TensorScaleB>
__aicore__ inline void SetWaveWeightL2CacheHint(const typename MatmulConfig::ProblemConfig &config,
                                                bool coversWholeExpert, TensorB &gmB, TensorScaleB &gmScaleB)
{
    constexpr uint64_t cacheLineBytes = 128U;
    // coversWholeExpert prevents reuse across waves; m <= tileM prevents reuse across M tiles within a problem.
    bool hasNoLaterWeightReuse = coversWholeExpert && config.m <= config.tileM;

    /*
     * NZ guarantees physical block alignment. For ND/DN(transB), K is contiguous; bypass L2 only when each
     * physical K-row size is a multiple of 128B. Require 256 logical elements for both formats:
     * packed FP4 uses 128B and FP8 uses 256B. This is conservative for FP8 but never enables an unsafe bypass.
     */
    bool bypassWeightL2 = hasNoLaterWeightReuse;
    if constexpr (!IsWeightNz) {
        bypassWeightL2 = bypassWeightL2 && config.k % 256U == 0U;
    }
    gmB.set_l2_cache_hint(bypassWeightL2 ? asc::te::cache_mode::disable : asc::te::cache_mode::normal);

    /*
     * ScaleBDN is contiguous in N, with C0_SIZE_SCALE scales per logical N. Check the full N-row stride;
     * fixed tile-N=256 guarantees 128B alignment for tile strides, so no dynamic baseN check is needed.
     */
    constexpr uint64_t scaleTileNStrideBytes = static_cast<uint64_t>(L1_TILE_N) * MatmulConfig::C0_SIZE_SCALE *
                                               sizeof(typename MatmulConfig::ElementMxScaleBType);
    static_assert(scaleTileNStrideBytes % cacheLineBytes == 0U, "ScaleB tile-N stride must be cache-line aligned");
    uint64_t scaleNStrideBytes = static_cast<uint64_t>(config.n) * MatmulConfig::C0_SIZE_SCALE *
                                 sizeof(typename MatmulConfig::ElementMxScaleBType);
    bool bypassScaleL2 = hasNoLaterWeightReuse && scaleNStrideBytes % cacheLineBytes == 0U;
    gmScaleB.set_l2_cache_hint(bypassScaleL2 ? asc::te::cache_mode::disable : asc::te::cache_mode::normal);
}

// Hold all GMM tensors; callers supply zero-address placeholders for bias or C with no backing storage.
template <typename Scheduler, typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB,
          typename TensorBias, typename TensorC>
struct GroupMatmulWorkSet {
    Scheduler &scheduler;
    TensorA &gmA;
    TensorB &gmB;
    TensorScaleA &gmScaleA;
    TensorScaleB &gmScaleB;
    TensorBias &gmBias;
    TensorC &gmC;
};

} // namespace GmmKernel
} // namespace MegaDispatchSendImpl

#endif // MEGA_DISPATCH_SEND_GMM_COMMON_H
