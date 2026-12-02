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
 * Description: Common gated-activation data structures, parameters and constants.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef MEGA_DISPATCH_SEND_ARCH35_ACTIVATION_COMMON_H
#define MEGA_DISPATCH_SEND_ARCH35_ACTIVATION_COMMON_H

#if defined(__DAV_C310__)
#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../../../common/atten_send_constants.h"

namespace MegaDispatchSendImpl {
namespace Activation {

// Activation implementations partition the main loop by FP32 register width.
constexpr uint32_t VECTOR_LENGTH_FP32 = AscendC::VECTOR_REG_WIDTH / sizeof(float);

// Convert inputs to FP32 for activation register computations.
constexpr AscendC::Reg::CastTrait CAST_INPUT_TO_FP32 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                        AscendC::Reg::MaskMergeMode::ZEROING,
                                                        AscendC::RoundMode::UNKNOWN};

// Write activation results to BF16 UB; quantization runs separately afterward.
constexpr AscendC::Reg::CastTrait CAST_FP32_TO_BF16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                       AscendC::Reg::MaskMergeMode::ZEROING,
                                                       AscendC::RoundMode::CAST_RINT};

/*
 * Complete execution context for one gated-activation tile.
 *
 * Block Epilogue materializes addresses, physical row strides, loop counts and tail masks before dispatch;
 * activation implementations consume these values. This structure holds no VF objects such as RegTensor or MaskReg.
 */
template <typename InputType>
struct GatedActivationTileContext {
    __ubuf__ InputType *gate;
    __ubuf__ InputType *up;
    __ubuf__ bfloat16_t *output;
    __ubuf__ float *topkWeights;

    __ubuf__ InputType *gateTail;
    __ubuf__ InputType *upTail;
    __ubuf__ bfloat16_t *outputTail;
    __ubuf__ bfloat16_t *additionalPaddingOutput;

    uint32_t inputRowStrideElements;
    uint32_t outputRowStrideElements;
    uint16_t rowLoopCount;
    uint16_t fullVectorLoopCount;
    // Boolean flag used directly as the VF loop bound for the tail vector.
    uint16_t needTailVectorCompute;
    // Boolean flag used directly as the VF loop bound for an extra zero-padding write.
    uint16_t needAdditionalPaddingStore;

    // UpdateMask takes a mutable reference; copy these counts into local variables before calling it.
    uint32_t tailComputeMaskElementCount;
    uint32_t tailStoreMaskElementCount;
    uint32_t additionalPaddingStoreMaskElementCount;
};

} // namespace Activation
} // namespace MegaDispatchSendImpl

#endif // defined(__DAV_C310__)
#endif // MEGA_DISPATCH_SEND_ARCH35_ACTIVATION_COMMON_H
