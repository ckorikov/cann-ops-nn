/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_add_layer_norm.cpp
 * \brief
 */

#include "../add_layer_norm/add_layer_norm_kernel.h"
#include "../add_layer_norm/add_layer_norm_normal_special_reduce.h"
#include "../add_layer_norm/add_layer_norm_single_row_less_tensor.h"
#include "../add_layer_norm/add_layer_norm_special_kernel.h"

extern "C" __global__ __aicore__ void inplace_add_layer_norm(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
    GM_ADDR workspace, GM_ADDR tiling)
{
    TILING_KEY_IS(0);
    TILING_KEY_IS(10);
    TILING_KEY_IS(20);
    TILING_KEY_IS(30);
    TILING_KEY_IS(40);
    TILING_KEY_IS(50);
    TILING_KEY_IS(1);
    TILING_KEY_IS(11);
    TILING_KEY_IS(21);
    TILING_KEY_IS(31);
    TILING_KEY_IS(41);
    TILING_KEY_IS(51);
    TILING_KEY_IS(2);
    TILING_KEY_IS(12);
    TILING_KEY_IS(22);
    TILING_KEY_IS(32);
    TILING_KEY_IS(42);
    TILING_KEY_IS(52);
    TILING_KEY_IS(100);
    TILING_KEY_IS(110);
    TILING_KEY_IS(120);
    TILING_KEY_IS(130);
    TILING_KEY_IS(140);
    TILING_KEY_IS(150);
    TILING_KEY_IS(101);
    TILING_KEY_IS(111);
    TILING_KEY_IS(121);
    TILING_KEY_IS(131);
    TILING_KEY_IS(141);
    TILING_KEY_IS(151);
    TILING_KEY_IS(102);
    TILING_KEY_IS(112);
    TILING_KEY_IS(122);
    TILING_KEY_IS(132);
    TILING_KEY_IS(142);
    TILING_KEY_IS(152);
    TILING_KEY_IS(62);
    TILING_KEY_IS(162);
    TILING_KEY_IS(70);
    TILING_KEY_IS(170);
    TILING_KEY_IS(80);
    TILING_KEY_IS(180);
    TILING_KEY_IS(72);
    TILING_KEY_IS(172);
    TILING_KEY_IS(82);
    TILING_KEY_IS(182);
    TILING_KEY_IS(190);
    TILING_KEY_IS(192);
    TPipe pipe;
    GET_TILING_DATA(tiling_data, tiling);

#define INIT_AND_PROCESS                                                                                     \
    op.Init(                                                                                                 \
        x1, x2, gamma, beta, bias, y, mean, rstd, x, workspace, tiling_data.numCore, tiling_data.numLastDim, \
        tiling_data.numFirstDim, tiling_data.firstDimPerCore, tiling_data.firstDimPerCoreTail,               \
        tiling_data.firstDimPerTime, tiling_data.lastDimPerTime, tiling_data.eps, tiling_data.aveFactor,     \
        tiling_data.colMoveCnt, tiling_data.colTail, tiling_data.workspaceSize);                             \
    op.Process()
    #if TILING_KEY_VAR == 0
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 0> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 10
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 10> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 20
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 20> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 30
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 30> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 40
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 40> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 50
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 50> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 1
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 1> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 11
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 11> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 21
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 21> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 31
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 31> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 41
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 41> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 51
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 51> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 2
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 2> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 12
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 12> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 22
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 22> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 32
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 32> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 42
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 42> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 52
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 52> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 100
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 100> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 110
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 110> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 120
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 120> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 130
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 130> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 140
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 140> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 150
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 150> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 101
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 101> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 111
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 111> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 121
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 121> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 131
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 131> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 141
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 141> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 151
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 151> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 102
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 102> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 112
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 112> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 122
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 122> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 132
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 132> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 142
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 142> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 152
        KernelAddLayerNorm<DTYPE_X1, DTYPE_X2, DTYPE_GAMMA, DTYPE_X1, 152> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 62 // Better UB begin
        KernelAddLayerNormBetterUB<half, half, half, half, 62> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 162
        KernelAddLayerNormBetterUB<half, half, half, half, 162> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 70 // Normal Special Reduce begin
        KernelAddLayerNormNormalSpecialReduce<half, half, half, half, 70> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 170
        KernelAddLayerNormNormalSpecialReduce<half, half, half, half, 170> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 80
        KernelAddLayerNormNormalSpecialReduce<half, half, half, half, 80> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 180
        KernelAddLayerNormNormalSpecialReduce<half, half, half, half, 180> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 72
        KernelAddLayerNormNormalSpecialReduce<half, half, half, half, 72> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 172
        KernelAddLayerNormNormalSpecialReduce<half, half, half, half, 172> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 82
        KernelAddLayerNormNormalSpecialReduce<half, half, half, half, 82> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 182
        KernelAddLayerNormNormalSpecialReduce<half, half, half, half, 182> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 190 // Single Row Less Tensor begin
        KernelAddLayerNormSingleRowLessTensor<DTYPE_X1, DTYPE_X2, float, DTYPE_X1, 190> op(&pipe);
        INIT_AND_PROCESS;
    #elif TILING_KEY_VAR == 192
        KernelAddLayerNormSingleRowLessTensor<DTYPE_X1, DTYPE_X2, float, DTYPE_X1, 192> op(&pipe);
        INIT_AND_PROCESS;
    #endif
}
