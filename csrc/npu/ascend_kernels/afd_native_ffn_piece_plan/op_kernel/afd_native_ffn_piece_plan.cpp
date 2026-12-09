// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

#include "afd_native_pa_piece_planner.hpp"

using namespace AfdNativeFfnPiecePlanConfig;
using namespace deep_ep::afd::pa_piece_planner;

extern "C" __global__ __aicore__ void afd_native_ffn_piece_plan(GM_ADDR buffer, GM_ADDR nativeWorkspace,
    GM_ADDR control, GM_ADDR returnControl, GM_ADDR rankPrefix, GM_ADDR expertPrefix, GM_ADDR plan,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AfdNativeFfnPiecePlanTilingData);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR <= 4", AfdNativeFfnPiecePlanTilingData);
    GET_TILING_DATA_WITH_STRUCT(AfdNativeFfnPiecePlanTilingData, args, tiling);
    (void)workspace;
    AscendC::InitSocState();
    Plan result{};
    uint64_t generation = 0;
    uint32_t index = 0;
    uint32_t final = 0;
    ResultStatus status = kInvalid;
    if (TILING_KEY_IS(1)) {
        status = PlanPiece<4, kHidden * 2, 0>(buffer, nativeWorkspace, control, returnControl,
            rankPrefix, expertPrefix, args, generation, index, final, result);
    } else if (TILING_KEY_IS(2)) {
        status = PlanPiece<4, kHidden, kFp8ScalePacks * sizeof(int16_t)>(buffer, nativeWorkspace, control,
            returnControl, rankPrefix, expertPrefix, args, generation, index, final, result);
    } else if (TILING_KEY_IS(3)) {
        status = PlanPiece<8, kHidden * 2, 0>(buffer, nativeWorkspace, control, returnControl,
            rankPrefix, expertPrefix, args, generation, index, final, result);
    } else if (TILING_KEY_IS(4)) {
        status = PlanPiece<8, kHidden, kFp8ScalePacks * sizeof(int16_t)>(buffer, nativeWorkspace, control,
            returnControl, rankPrefix, expertPrefix, args, generation, index, final, result);
    }
    auto* output = reinterpret_cast<__gm__ uint64_t*>(plan);
    AscendC::WriteGmByPassDCache(output + kGeneration, generation);
    AscendC::WriteGmByPassDCache(output + kPieceIndex, static_cast<uint64_t>(index));
    AscendC::WriteGmByPassDCache(output + kFinalPiece, static_cast<uint64_t>(final));
    AscendC::WriteGmByPassDCache(output + kValidRows, result.valid);
    AscendC::WriteGmByPassDCache(output + kPhysicalRows, result.physical);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmByPassDCache(output + kStatus, static_cast<uint64_t>(status));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
