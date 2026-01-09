/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Cao Xiaojuan <@c15503545287>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */
/*!
 * \file matmul_fp32_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __MATMUL_FP32_TILLING_DATA_H__
#define __MATMUL_FP32_TILLING_DATA_H__

#include "Kernel_tiling/Kernel_tiling.h"

struct MatmulFp32RunInfo {
    uint32_t transA;
    uint32_t transB;
};

struct MatmulFp32TilingData {
    TCubeTiling tCubeTiling;
    MatmulFp32RunInfo matmulFp32RunInfo;
};
#endif
