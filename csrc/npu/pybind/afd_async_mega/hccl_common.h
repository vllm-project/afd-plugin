/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
 * Description: Resolve HCCL communication interfaces used by Mega bindings.
 * Create: 2026-11-16
 * Note: MIT covers the adaptations; original CANN code retains its notice above.
 * History: 2026-11-30 distinguish MIT adaptations and normalize English comments.
 */

#ifndef CANN_OPS_TRANSFORMER_HCCL_COMMON_H
#define CANN_OPS_TRANSFORMER_HCCL_COMMON_H

#include "aclnn_common.h"
#include <torch_npu/csrc/framework/utils/OpAdapter.h>
#include <dlfcn.h>
#include <vector>
#include <functional>
#include <type_traits>
#include <ATen/Tensor.h>
#include <acl/acl_base.h>
#include <acl/acl_rt.h>
#include <c10/util/Exception.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/framework/interface/EnvVariables.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/core/npu/DeviceUtils.h"
#include "hccl/hccl_res.h"
#include "hccl/hcomm_res_defs.h"
#include "hccl/hccl_rank_graph.h"
#if __has_include("torch_npu/csrc/flopcount/FlopCount.h")
#include "torch_npu/csrc/flopcount/FlopCount.h"
#endif
#define NPU_NAME_SPACE at_npu::native

using _HcclKfcAllocOpArgs = HcclResult (*)(void **);                                      // Create communication configuration.
using _HcclKfcOpArgsSetAlgConfig = HcclResult (*)(void *, char *);                        // Set communication type.
using _HcclKfcOpArgsSetCommEngine = HcclResult (*)(void *, uint8_t);                      // Set communication engine.
using _HcclCreateOpResCtx = HcclResult (*)(HcclComm, uint8_t, void *, void **);           // Create HcclContext.
using _HcclGetRemoteIpcHcclBuf = HcclResult (*)(HcclComm, uint64_t, void **, uint64_t *); // Get remote buffer address.
using _HcclKfcFreeOpArgs = HcclResult (*)(void *);                                        // Release communication configuration.
using _HcclCommGetHandleWithName = HcclResult (*)(const char *, HcclComm *); // Get groupHandle by groupName.
using _HcclGetRankSize = HcclResult (*)(HcclComm, uint32_t *);               // Get communication-group size.
using _HcclGetRankId = HcclResult (*)(HcclComm, uint32_t *);                 // Get local rank ID.
using _HcclGetHcclBuffer = HcclResult (*)(HcclComm, void **, uint64_t *);    // Get local buffer address.

// Get the communication handle by group name.
using _HcomGetCommHandleByGroup = HcclResult (*)(const char *, HcclComm *);
// Get communication links between ranks.
using _HcclRankGraphGetLinks = HcclResult (*)(HcclComm, uint32_t, uint32_t, uint32_t, CommLink **, uint32_t *);
// Get network-layer information.
using _HcclRankGraphGetLayers = HcclResult (*)(HcclComm, uint32_t **, uint32_t *);
// Get the hardware topology type for each layer.
using _HcclRankGraphGetTopoTypeByLayer = HcclResult (*)(HcclComm, uint32_t, CommTopo *);
// Query topology instances and their local endpoints within CUSTOM layers.
using _HcclRankGraphGetTopoInstsByLayer = HcclResult (*)(HcclComm, uint32_t, uint32_t **, uint32_t *);
using _HcclRankGraphGetTopoType = HcclResult (*)(HcclComm, uint32_t, uint32_t, CommTopo *);
using _HcclRankGraphGetRanksByTopoInst = HcclResult (*)(HcclComm, uint32_t, uint32_t, uint32_t **, uint32_t *);
using _HcclRankGraphGetEndpointNum = HcclResult (*)(HcclComm, uint32_t, uint32_t, uint32_t *);
using _HcclRankGraphGetEndpointDesc = HcclResult (*)(HcclComm, uint32_t, uint32_t, uint32_t *, EndpointDesc *);
// Get the rank count for each layer.
using _HcclRankGraphGetRankSizeByLayer = HcclResult (*)(HcclComm, uint32_t, uint32_t *);
// Initialize channel descriptors.
using _HcclRankGraphGetRanksByLayer = HcclResult (*)(HcclComm, uint32_t, uint32_t **, uint32_t *);
// Get channel handles.
using _HcclChannelAcquire = HcclResult (*)(HcclComm, CommEngine, HcclChannelDesc *, uint32_t, ChannelHandle *);
// Get a buffer through a channel.
using _HcclChannelGetHcclBuffer = HcclResult (*)(HcclComm, ChannelHandle, void **, uint64_t *);
// Create engine context.
using _HcclEngineCtxCreate = HcclResult (*)(HcclComm, const char *, CommEngine, uint64_t, void **);
// Get engine context.
using _HcclEngineCtxGet = HcclResult (*)(HcclComm, const char *, CommEngine, void **, uint64_t *);
// Copy context.
using _HcclEngineCtxCopy = HcclResult (*)(HcclComm, CommEngine, const char *, void *, uint64_t, uint64_t);
// HcclBarrier
using _HcclBarrier = HcclResult (*)(HcclComm, aclrtStream);
// Register memory with the communication group.
using _HcclCommMemReg = HcclResult (*)(HcclComm, const char *, const CommMem *, HcclMemHandle *);
// Get remote registered memory through a channel.
using _HcclChannelGetRemoteMems = HcclResult (*)(HcclComm, ChannelHandle, uint32_t *, CommMem **, char ***);

static _HcclKfcAllocOpArgs HcclKfcAllocOpArgsFunc = nullptr;
static _HcclKfcOpArgsSetAlgConfig HcclKfcOpArgsSetAlgConfigFunc = nullptr;
static _HcclKfcOpArgsSetCommEngine HcclKfcOpArgsSetCommEngineFunc = nullptr;
static _HcclCreateOpResCtx HcclCreateOpResCtxFunc = nullptr;
static _HcclGetRemoteIpcHcclBuf HcclGetRemoteIpcHcclBufFunc = nullptr;
static _HcclKfcFreeOpArgs HcclKfcFreeOpArgsFunc = nullptr;
static _HcclCommGetHandleWithName HcclCommGetHandleWithNameFunc = nullptr;
static _HcclGetRankSize HcclGetRankSizeFunc = nullptr;
static _HcclGetRankId HcclGetRankIdFunc = nullptr;
static _HcclGetHcclBuffer HcclGetHcclBufferFunc = nullptr;

// New HCCL EngineCtx API function pointers.
static _HcomGetCommHandleByGroup HcomGetCommHandleByGroupFunc = nullptr;
static _HcclRankGraphGetLinks HcclRankGraphGetLinksFunc = nullptr;
static _HcclRankGraphGetLayers HcclRankGraphGetLayersFunc = nullptr;
static _HcclRankGraphGetTopoTypeByLayer HcclRankGraphGetTopoTypeByLayerFunc = nullptr;
static _HcclRankGraphGetTopoInstsByLayer HcclRankGraphGetTopoInstsByLayerFunc = nullptr;
static _HcclRankGraphGetTopoType HcclRankGraphGetTopoTypeFunc = nullptr;
static _HcclRankGraphGetRanksByTopoInst HcclRankGraphGetRanksByTopoInstFunc = nullptr;
static _HcclRankGraphGetEndpointNum HcclRankGraphGetEndpointNumFunc = nullptr;
static _HcclRankGraphGetEndpointDesc HcclRankGraphGetEndpointDescFunc = nullptr;
static _HcclRankGraphGetRankSizeByLayer HcclRankGraphGetRankSizeByLayerFunc = nullptr;
static _HcclRankGraphGetRanksByLayer HcclRankGraphGetRanksByLayerFunc = nullptr;
static _HcclChannelAcquire HcclChannelAcquireFunc = nullptr;
static _HcclChannelGetHcclBuffer HcclChannelGetHcclBufferFunc = nullptr;
static _HcclEngineCtxCreate HcclEngineCtxCreateFunc = nullptr;
static _HcclEngineCtxGet HcclEngineCtxGetFunc = nullptr;
static _HcclEngineCtxCopy HcclEngineCtxCopyFunc = nullptr;
static _HcclBarrier HcclBarrierFunc = nullptr;
static _HcclCommMemReg HcclCommMemRegFunc = nullptr;
static _HcclChannelGetRemoteMems HcclChannelGetRemoteMemsFunc = nullptr;

inline const char *GetHcclLibName(void)
{
    return "libhccl.so";
}

inline const char *GetHcclFwkLibName(void)
{
    return "libhccl_fwk.so";
}

template <typename T>
inline T GetFuncAddr(void *opApiHandler, const char *libName, const char *apiName)
{
    auto funcAddr = GetOpApiFuncAddrInLib(opApiHandler, GetHcclLibName(), apiName);
    if (funcAddr == nullptr) {
        ASCEND_LOGW("dlsym %s from %s failed, error:%s", apiName, GetHcclLibName(), dlerror());
        return nullptr;
    }
    T func = reinterpret_cast<T>(funcAddr);
    return func;
}

template <typename T>
inline T GetHcclFuncAddr(const char *apiName)
{
    static auto opApiHandler = GetOpApiLibHandler(GetHcclLibName());
    if (opApiHandler == nullptr) {
        return nullptr;
    }
    return GetFuncAddr<T>(opApiHandler, GetHcclLibName(), apiName);
}

template <typename T>
inline T GetHcclFwkFuncAddr(const char *apiName)
{
    static auto opApiHandler = GetOpApiLibHandler(GetHcclFwkLibName());
    if (opApiHandler == nullptr) {
        return nullptr;
    }
    return GetFuncAddr<T>(opApiHandler, GetHcclFwkLibName(), apiName);
}

inline void InitHcclFunctions()
{
    HcclKfcAllocOpArgsFunc = GetHcclFuncAddr<_HcclKfcAllocOpArgs>("HcclKfcAllocOpArgs"); // Create communication configuration.
    TORCH_CHECK(HcclKfcAllocOpArgsFunc != nullptr, "getHcclKfcAllocOpArgs failed.");
    HcclKfcFreeOpArgsFunc = GetHcclFuncAddr<_HcclKfcFreeOpArgs>("HcclKfcFreeOpArgs"); // Release communication configuration.
    TORCH_CHECK(HcclKfcFreeOpArgsFunc != nullptr, "getHcclKfcFreeOpArgs failed.");
    HcclKfcOpArgsSetCommEngineFunc =
        GetHcclFuncAddr<_HcclKfcOpArgsSetCommEngine>("HcclKfcOpArgsSetCommEngine"); // Set communication engine.
    TORCH_CHECK(HcclKfcOpArgsSetCommEngineFunc != nullptr, "getHcclKfcOpArgsSetCommEngine failed.");
    HcclGetRankIdFunc = GetHcclFuncAddr<_HcclGetRankId>("HcclGetRankId"); // Get local rank ID.
    TORCH_CHECK(HcclGetRankIdFunc != nullptr, "getFuncHcclGetRankId failed.");
    HcclGetHcclBufferFunc = GetHcclFuncAddr<_HcclGetHcclBuffer>("HcclGetHcclBuffer"); // Get local buffer address.
    TORCH_CHECK(HcclGetHcclBufferFunc != nullptr, "getFuncHcclGetHcclBuffer failed.");
    HcclGetRemoteIpcHcclBufFunc =
        GetHcclFwkFuncAddr<_HcclGetRemoteIpcHcclBuf>("HcclGetRemoteIpcHcclBuf"); // Get remote buffer address.
    TORCH_CHECK(HcclGetRemoteIpcHcclBufFunc != nullptr, "getFuncHcclGetRemoteIpcHcclBuf failed.");
    HcclKfcOpArgsSetAlgConfigFunc =
        GetHcclFuncAddr<_HcclKfcOpArgsSetAlgConfig>("HcclKfcOpArgsSetAlgConfig"); // Set communication type.
    TORCH_CHECK(HcclKfcOpArgsSetAlgConfigFunc != nullptr, "getFuncHcclKfcOpArgsSetAlgConfig failed.");
    HcclCommGetHandleWithNameFunc =
        GetHcclFwkFuncAddr<_HcclCommGetHandleWithName>("HcclCommGetHandleWithName"); // Get groupHandle by groupName.
    TORCH_CHECK(HcclCommGetHandleWithNameFunc != nullptr, "getFuncHcclCommGetHandleWithName failed.");
    HcclCreateOpResCtxFunc = GetHcclFuncAddr<_HcclCreateOpResCtx>("HcclCreateOpResCtx"); // Create HcclContext.
    TORCH_CHECK(HcclCreateOpResCtxFunc != nullptr, "getFuncHcclCreateOpResCtx failed.");
    HcclGetRankSizeFunc = GetHcclFuncAddr<_HcclGetRankSize>("HcclGetRankSize"); // Get communication-group size.
    TORCH_CHECK(HcclGetRankSizeFunc != nullptr, "getFuncHcclGetRankSize failed.");
    HcclBarrierFunc = GetHcclFuncAddr<_HcclBarrier>("HcclBarrier"); // Execute barrier synchronization.
    TORCH_CHECK(HcclBarrierFunc != nullptr, "getFuncHcclBarrier failed.");
}

inline void InitHcclRankGraphFunctions()
{
    HcclRankGraphGetLinksFunc = GetHcclFwkFuncAddr<_HcclRankGraphGetLinks>("HcclRankGraphGetLinks");
    TORCH_CHECK(HcclRankGraphGetLinksFunc != nullptr, "getHcclRankGraphGetLinks failed.");
    HcclRankGraphGetLayersFunc = GetHcclFwkFuncAddr<_HcclRankGraphGetLayers>("HcclRankGraphGetLayers");
    TORCH_CHECK(HcclRankGraphGetLayersFunc != nullptr, "getHcclRankGraphGetLayers failed.");
    HcclRankGraphGetTopoTypeByLayerFunc =
        GetHcclFwkFuncAddr<_HcclRankGraphGetTopoTypeByLayer>("HcclRankGraphGetTopoTypeByLayer");
    TORCH_CHECK(HcclRankGraphGetTopoTypeByLayerFunc != nullptr, "getHcclRankGraphGetTopoTypeByLayer failed.");
    HcclRankGraphGetTopoInstsByLayerFunc =
        GetHcclFwkFuncAddr<_HcclRankGraphGetTopoInstsByLayer>("HcclRankGraphGetTopoInstsByLayer");
    TORCH_CHECK(HcclRankGraphGetTopoInstsByLayerFunc != nullptr, "getHcclRankGraphGetTopoInstsByLayer failed.");
    HcclRankGraphGetTopoTypeFunc = GetHcclFwkFuncAddr<_HcclRankGraphGetTopoType>("HcclRankGraphGetTopoType");
    TORCH_CHECK(HcclRankGraphGetTopoTypeFunc != nullptr, "getHcclRankGraphGetTopoType failed.");
    HcclRankGraphGetRanksByTopoInstFunc =
        GetHcclFwkFuncAddr<_HcclRankGraphGetRanksByTopoInst>("HcclRankGraphGetRanksByTopoInst");
    TORCH_CHECK(HcclRankGraphGetRanksByTopoInstFunc != nullptr, "getHcclRankGraphGetRanksByTopoInst failed.");
    HcclRankGraphGetEndpointNumFunc = GetHcclFwkFuncAddr<_HcclRankGraphGetEndpointNum>("HcclRankGraphGetEndpointNum");
    TORCH_CHECK(HcclRankGraphGetEndpointNumFunc != nullptr, "getHcclRankGraphGetEndpointNum failed.");
    HcclRankGraphGetEndpointDescFunc =
        GetHcclFwkFuncAddr<_HcclRankGraphGetEndpointDesc>("HcclRankGraphGetEndpointDesc");
    TORCH_CHECK(HcclRankGraphGetEndpointDescFunc != nullptr, "getHcclRankGraphGetEndpointDesc failed.");
    HcclRankGraphGetRankSizeByLayerFunc =
        GetHcclFwkFuncAddr<_HcclRankGraphGetRankSizeByLayer>("HcclRankGraphGetRankSizeByLayer");
    TORCH_CHECK(HcclRankGraphGetRankSizeByLayerFunc != nullptr, "getHcclRankGraphGetRankSizeByLayer failed.");
    HcclRankGraphGetRanksByLayerFunc =
        GetHcclFwkFuncAddr<_HcclRankGraphGetRanksByLayer>("HcclRankGraphGetRanksByLayer");
    TORCH_CHECK(HcclRankGraphGetRanksByLayerFunc != nullptr, "getHcclRankGraphGetRanksByLayer failed.");
}

// Initialize the new EngineCtx APIs from libhccl_fwk.so.
inline void InitHcclEngineCtxFunctions()
{
    HcomGetCommHandleByGroupFunc = GetHcclFwkFuncAddr<_HcomGetCommHandleByGroup>("HcomGetCommHandleByGroup");
    TORCH_CHECK(HcomGetCommHandleByGroupFunc != nullptr, "getHcomGetCommHandleByGroup failed.");
    InitHcclRankGraphFunctions();
    HcclChannelAcquireFunc = GetHcclFwkFuncAddr<_HcclChannelAcquire>("HcclChannelAcquire");
    TORCH_CHECK(HcclChannelAcquireFunc != nullptr, "getHcclChannelAcquire failed.");
    HcclChannelGetHcclBufferFunc = GetHcclFwkFuncAddr<_HcclChannelGetHcclBuffer>("HcclChannelGetHcclBuffer");
    TORCH_CHECK(HcclChannelGetHcclBufferFunc != nullptr, "getHcclChannelGetHcclBuffer failed.");
    HcclEngineCtxCreateFunc = GetHcclFwkFuncAddr<_HcclEngineCtxCreate>("HcclEngineCtxCreate");
    TORCH_CHECK(HcclEngineCtxCreateFunc != nullptr, "getHcclEngineCtxCreate failed.");
    HcclEngineCtxGetFunc = GetHcclFwkFuncAddr<_HcclEngineCtxGet>("HcclEngineCtxGet");
    TORCH_CHECK(HcclEngineCtxGetFunc != nullptr, "getHcclEngineCtxGet failed.");
    HcclEngineCtxCopyFunc = GetHcclFwkFuncAddr<_HcclEngineCtxCopy>("HcclEngineCtxCopy");
    TORCH_CHECK(HcclEngineCtxCopyFunc != nullptr, "getHcclEngineCtxCopy failed.");
    HcclGetHcclBufferFunc = GetHcclFwkFuncAddr<_HcclGetHcclBuffer>("HcclGetHcclBuffer"); // Get local buffer address.
    TORCH_CHECK(HcclGetHcclBufferFunc != nullptr, "getFuncHcclGetHcclBuffer failed.");
    HcclGetRankIdFunc = GetHcclFwkFuncAddr<_HcclGetRankId>("HcclGetRankId"); // Get local rank ID.
    TORCH_CHECK(HcclGetRankIdFunc != nullptr, "getFuncHcclGetRankId failed.");
    HcclGetRankSizeFunc = GetHcclFwkFuncAddr<_HcclGetRankSize>("HcclGetRankSize"); // Get communication-group size.
    TORCH_CHECK(HcclGetRankSizeFunc != nullptr, "getFuncHcclGetRankSize failed.");
    HcclCommMemRegFunc = GetHcclFwkFuncAddr<_HcclCommMemReg>("HcclCommMemReg");
    TORCH_CHECK(HcclCommMemRegFunc != nullptr, "getHcclCommMemReg failed.");
    HcclChannelGetRemoteMemsFunc = GetHcclFwkFuncAddr<_HcclChannelGetRemoteMems>("HcclChannelGetRemoteMems");
    TORCH_CHECK(HcclChannelGetRemoteMemsFunc != nullptr, "getHcclChannelGetRemoteMems failed.");
}

#endif // CANN_OPS_TRANSFORMER_HCCL_COMMON_H
