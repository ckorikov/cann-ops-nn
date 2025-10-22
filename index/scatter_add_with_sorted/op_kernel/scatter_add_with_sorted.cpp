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
 * \file scatter_add_with_sorted.cpp
 * \brief
 */
#include "scatter_add_float_with_sorted.h"
#include "scatter_add_int_with_sorted.h"
#include "scatter_with_sorted.h"

#define CALL_OP_IMPL_SCATTER(...)                                            \
    do {                                                                     \
        KernelScatterWithSorted<__VA_ARGS__> op;                             \
        op.Init(tilingDevice, &pipe, var, value, sorted_index, pos, output); \
        op.Process();                                                        \
    } while (0)

#define CALL_OP_IMPL_FLOAT(...)                                              \
    do {                                                                     \
        KernelScatterAddFloatWithSorted<__VA_ARGS__> op;                     \
        op.Init(tilingDevice, &pipe, var, value, sorted_index, pos, output); \
        op.Process();                                                        \
    } while (0)

#define CALL_OP_IMPL_INT(...)                                           \
    do {                                                                \
        KernelScatterAddIntWithSorted<__VA_ARGS__> op;                  \
        op.Init(tilingDevice, &pipe, var, value, sorted_index, output); \
        op.Process();                                                   \
    } while (0)

extern "C" __global__ __aicore__ void scatter_add_with_sorted(
    GM_ADDR var, GM_ADDR value, GM_ADDR sorted_index, GM_ADDR pos, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    TILING_KEY_IS(1);
    TILING_KEY_IS(2);
    TILING_KEY_IS(3);
    TILING_KEY_IS(4);
    TILING_KEY_IS(5);
    TILING_KEY_IS(6);
    TILING_KEY_IS(11);
    TILING_KEY_IS(12);
    TILING_KEY_IS(13);
    TILING_KEY_IS(14);
    TILING_KEY_IS(15);
    TILING_KEY_IS(16);
    GET_TILING_DATA(tiling_data, tiling);
    const ScatterAddWithSortedTilingData* __restrict tilingDevice = &tiling_data;
    TPipe pipe;

    #if TILING_KEY_VAR == 1
        CALL_OP_IMPL_SCATTER(float);
    #elif TILING_KEY_VAR == 2
        CALL_OP_IMPL_SCATTER(half);
    #elif TILING_KEY_VAR == 3
        CALL_OP_IMPL_SCATTER(int);
    #elif TILING_KEY_VAR == 4
        CALL_OP_IMPL_SCATTER(uint8_t);
    #elif TILING_KEY_VAR == 5
        CALL_OP_IMPL_SCATTER(int8_t);
    #elif TILING_KEY_VAR == 6
        CALL_OP_IMPL_SCATTER(bfloat16_t);
    #elif TILING_KEY_VAR == 11
        CALL_OP_IMPL_FLOAT(float);
    #elif TILING_KEY_VAR == 12
        CALL_OP_IMPL_FLOAT(half);
    #elif TILING_KEY_VAR == 13
        CALL_OP_IMPL_INT(int);
    #elif TILING_KEY_VAR == 14
        CALL_OP_IMPL_INT(uint8_t);
    #elif TILING_KEY_VAR == 15
        CALL_OP_IMPL_INT(int8_t);
    #elif TILING_KEY_VAR == 16
        CALL_OP_IMPL_FLOAT(bfloat16_t);
    #endif
}
