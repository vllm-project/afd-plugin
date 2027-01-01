// SPDX-License-Identifier: MIT
#pragma once
#define DTYPE_X bfloat16_t
#define DTYPE_Y bfloat16_t
#define DTYPE_ALL_WEIGHT bfloat16_t
#define DTYPE_ALL_BIAS float
#define DTYPE_ALL_SCALE float
#define GMM_FLOAT
#define AFD_DIRECT_BF16_IO
#include "afd_platform.h"
#include "afd_gmm_params.h"
#include "grouped_matmul.h"

namespace AfdGmm {
using namespace GROUPED_MATMUL;
using ND = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using Bias = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
using Types = MMImplType<ND, ND, ND, Bias, matmulCFGUnitFlag>;

__aicore__ inline void Down(GM_ADDR x, GM_ADDR w, GM_ADDR groups, GM_ADDR layer, GM_ADDR y, int cap) {
    TPipe pipe;
    GMMBaseParams p{};
    p.groupNum = 16;
    p.groupType = 0;
    p.groupListType = 1;
    p.singleWeight = p.singleX = p.singleY = 1;
    p.coreNum = cube_core_cnt;
    p.layerNum = 26;
    p.m = cap;
    p.k = 1408;
    p.n = 2048;
    TCubeTiling t{};
    t.M = cap; t.N = p.n; t.Ka = t.Kb = p.k;
    // CalMMTiling and CalcStepKaKb, specialized for 910B A16W16
    // split-M, ND, no bias, no scales. No graph-time host count read.
    constexpr unsigned l0A = l0_a_size, l0B = l0_b_size, l0C = l0_c_size;
    constexpr unsigned l1Part = l1_size / 2, buffers = 2, bytes = 2;
    constexpr unsigned baseN = 256;
    constexpr unsigned baseK = (l0B / buffers / (baseN * bytes)) / 16 * 16;
    constexpr unsigned fromA = l0A / buffers / (baseK * bytes);
    constexpr unsigned fromC = l0C / (baseN * sizeof(float));
    constexpr unsigned maxM = fromA < fromC ? fromA : fromC;
    unsigned baseM = cap < maxM ? (cap + 15) / 16 * 16 : maxM;
    t.singleCoreM = t.baseM = baseM;
    t.singleCoreN = t.baseN = baseN;
    t.singleCoreK = p.k;
    t.baseK = baseK;
    t.stepM = t.stepN = 1;
    t.stepKb = l1Part / buffers / (baseN * baseK * bytes);
    t.stepKa = (l1Part / buffers / (baseM * baseK * bytes)) / t.stepKb * t.stepKb;
    t.depthA1 = t.stepKa * buffers;
    t.depthB1 = t.stepKb * buffers;
    t.dbL0A = t.dbL0B = 2; t.dbL0C = 1;
    t.usedCoreNum = p.coreNum;
    Types::MT mm;
    mm.SetSubBlockIdx(0);
    mm.Init(&t, &pipe);
    GMMCompute<Types, false> compute(mm);
    compute.Init(x,w,nullptr,nullptr,nullptr,nullptr,nullptr,groups,nullptr,y,
                 nullptr,LayeredReadLayerIndex(layer)-1,&p,&t,&pipe);
    GMMProcess<decltype(compute)> process(compute);
    process.Init(&p, nullptr, nullptr, groups, nullptr);
    process.InitStaticTiling(t.baseM,t.baseN);
    process.Process();
}
}
