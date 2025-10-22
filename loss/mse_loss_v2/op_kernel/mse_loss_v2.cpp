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
 * \file mse_loss_v2.cpp
 * \brief
 */

#include "mse_loss_v2_none.h"
#include "mse_loss_v2_sum.h"
#include "mse_loss_v2_mean.h"

#define INIT_AND_PROCESS(mode, dtype)               \
    MSELossV2##mode<dtype> op(&pipe, &tiling_data); \
    op.Init(output, input, target, usrWorkspace);   \
    op.Process()

extern "C" __global__ __aicore__ void mse_loss_v2(
    GM_ADDR input, GM_ADDR target, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    TILING_KEY_IS(11);
    TILING_KEY_IS(12);
    TILING_KEY_IS(21);
    TILING_KEY_IS(22);
    TILING_KEY_IS(31);
    TILING_KEY_IS(32);
    TILING_KEY_IS(13);
    TILING_KEY_IS(23);
    TILING_KEY_IS(33);
    GET_TILING_DATA(tiling_data, tiling);

    AscendC::TPipe pipe;
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);

    using namespace MSELossV2Namespace;
    #if TILING_KEY_VAR == 11
        INIT_AND_PROCESS(None, float);
    #elif TILING_KEY_VAR == 12
        INIT_AND_PROCESS(None, half);
    #elif TILING_KEY_VAR == 21
        INIT_AND_PROCESS(Sum, float);
    #elif TILING_KEY_VAR == 22
        INIT_AND_PROCESS(Sum, half);
    #elif TILING_KEY_VAR == 31
        INIT_AND_PROCESS(Mean, float);
    #elif TILING_KEY_VAR == 32
        INIT_AND_PROCESS(Mean, half);
#if __CCE_AICORE__ != 200
    #elif TILING_KEY_VAR == 13
        INIT_AND_PROCESS(None, bfloat16_t);
    #elif TILING_KEY_VAR == 23
        INIT_AND_PROCESS(Sum, bfloat16_t);
    #elif TILING_KEY_VAR == 33
        INIT_AND_PROCESS(Mean, bfloat16_t);
#endif
    #endif
}