/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_fill_tiling_simt.cpp
 * \brief
 */
 
#include "inplace_index_fill_tiling_simt.h"
#include "log/log.h"

namespace optiling
{
bool InplaceIndexFillTilingSimt::IsCapable()
{
    return true;
}

void InplaceIndexFillTilingSimt::BlockTiling(uint64_t dataSize, uint64_t coreNum, uint64_t threadNum)
{
    uint64_t perBlockData = (dataSize + coreNum - 1) / coreNum;
    perBlockData = ((perBlockData + threadNum - 1) / threadNum) * threadNum;
    uint64_t usedCoreNum = (dataSize + perBlockData - 1) / perBlockData;
    uint64_t tailBlockData = dataSize - (usedCoreNum - 1) * perBlockData;

    tilingData_->perBlockData = perBlockData;
    tilingData_->usedCoreNum = usedCoreNum;
    tilingData_->tailBlockData = tailBlockData;    
}

ge::graphStatus InplaceIndexFillTilingSimt::DoOpTiling()
{
    coreNum_ = InplaceIndexFillCompileInfo.coreNum;
    uint64_t dataSize = InputData.totalDataSize;
    uint64_t threadNum = MAX_THREAD_NUM;

    BlockTiling(dataSize, coreNum, threadNum);

    while (tilingData_->usedCoreNum <= coreNum_ / 2 && threadNum > MIN_THREAD_NUM) {
        threadNum /= 2;
        BlockTiling(dataSize, coreNum, threadNum);
    }

    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t InplaceIndexFillTilingSimt::GetTilingKey() const
{
    return TILING_KEY_SIMT;
}

void InplaceIndexFillTilingSimt::SetTilingData()
{
    tilingData_->totalDataSize = inputData.totalDataSize;
    tilingData_->p = inputData.P;
    tilingData_->n = inputData.N;
    tilingData_->q = inputData.Q;
    tilingData_->tilingKeySimt = GetTilingKey();
}

void InplaceIndexFillTilingSimt::DumpTilingInfo()
{
    OP_LOGI(context_->GetNodeName(), "IndexFill tilingInfo is: %s", tilingData_->ToString().c_str());
}
REGISTER_OPS_TILING_TEMPLATE(InplaceIndexFill, InplaceIndexFillTilingSimt, 10);
}