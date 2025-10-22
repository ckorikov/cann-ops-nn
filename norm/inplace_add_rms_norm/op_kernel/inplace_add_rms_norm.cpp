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
 * \file inplace_add_rms_norm.cpp
 * \brief
 */
#include "../add_rms_norm/add_rms_norm.h"
#include "../add_rms_norm/add_rms_norm_split_d.h"
#include "../add_rms_norm/add_rms_norm_merge_n.h"
#include "../add_rms_norm/add_rms_norm_multi_n.h"
#include "../add_rms_norm/add_rms_norm_single_n.h"

using namespace AscendC;

#define GENERAL_OP_IMPL(templateClass, ...)              \
    do {                                                 \
        templateClass<__VA_ARGS__> op(&pipe);            \
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData); \
        op.Process();                                    \
    } while (0)

extern "C" __global__ __aicore__ void inplace_add_rms_norm(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling)
{
    TILING_KEY_IS(10);
    TILING_KEY_IS(20);
    TILING_KEY_IS(30);
    TILING_KEY_IS(11);
    TILING_KEY_IS(21);
    TILING_KEY_IS(31);
    TILING_KEY_IS(12);
    TILING_KEY_IS(22);
    TILING_KEY_IS(31);
    TILING_KEY_IS(13);
    TILING_KEY_IS(23);
    TILING_KEY_IS(33);
    TILING_KEY_IS(14);
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    #if TILING_KEY_VAR == 10
        GENERAL_OP_IMPL(KernelAddRmsNorm, half);
    #elif TILING_KEY_VAR == 20
        GENERAL_OP_IMPL(KernelAddRmsNorm, float);
    #elif TILING_KEY_VAR == 30
        GENERAL_OP_IMPL(KernelAddRmsNorm, bfloat16_t);
    #elif TILING_KEY_VAR == 11
        GENERAL_OP_IMPL(KernelAddRmsNormSplitD, half);
    #elif TILING_KEY_VAR == 21
        GENERAL_OP_IMPL(KernelAddRmsNormSplitD, float);
    #elif TILING_KEY_VAR == 31
        GENERAL_OP_IMPL(KernelAddRmsNormSplitD, bfloat16_t);
    #elif TILING_KEY_VAR == 12
        GENERAL_OP_IMPL(KernelAddRmsNormMergeN, half);
    #elif TILING_KEY_VAR == 22
        GENERAL_OP_IMPL(KernelAddRmsNormMergeN, float);
    #elif TILING_KEY_VAR == 32
        GENERAL_OP_IMPL(KernelAddRmsNormMergeN, bfloat16_t);
    #elif TILING_KEY_VAR == 13
        GENERAL_OP_IMPL(KernelAddRmsNormSingleN, half);
    #elif TILING_KEY_VAR == 23
        GENERAL_OP_IMPL(KernelAddRmsNormSingleN, float);
    #elif TILING_KEY_VAR == 33
        GENERAL_OP_IMPL(KernelAddRmsNormSingleN, bfloat16_t);
    #elif TILING_KEY_VAR == 14
        GENERAL_OP_IMPL(KernelAddRmsNormMultiN, half);
    #endif
}