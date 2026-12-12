// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the AFD plugin project
#ifndef AFD_LAYERED_MX_ADDR_H
#define AFD_LAYERED_MX_ADDR_H

#include "layered/layered_tensor_addr.h"

template <typename NativeTiling>
__aicore__ inline int64_t ReadMxLayer(GM_ADDR selector, GM_ADDR tiling)
{
    const auto layers = *reinterpret_cast<__gm__ uint64_t *>(tiling + sizeof(NativeTiling));
    const auto layer = LayeredReadLayerIndex(selector);
    return layer >= 0 && static_cast<uint64_t>(layer) < layers ? layer : 0;
}

#endif
