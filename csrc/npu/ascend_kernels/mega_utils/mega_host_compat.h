/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Adapt installed CANN host math and logging interfaces for Mega tiling.
 * Create: 2026-11-16
 * Note: MIT covers this split-development code; see the repository LICENSE.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#pragma once
#include <type_traits>
#include "op_common/op_host/util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#ifndef OPS_UTILS_LOG_SUB_MOD_NAME
#define OPS_UTILS_LOG_SUB_MOD_NAME "CAM_MEGA"
#endif
#ifndef OPS_UTILS_LOG_PACKAGE_TYPE
#define OPS_UTILS_LOG_PACKAGE_TYPE "[CAM]"
#endif
#include "ops_log.h"
// Split tiling uses only these header-only math helpers from the upstream
// aggregate MC2 host headers. Keep all call sites and calculations unchanged.
namespace ops {
using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
}
#ifndef OP_LOGE
#define OP_LOGE(node, ...) OPS_LOG_E(node, __VA_ARGS__)
#endif
