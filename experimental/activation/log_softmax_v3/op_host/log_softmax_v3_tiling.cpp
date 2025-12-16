/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v3_tiling.cpp
 * \brief LogSoftmaxV3 tiling source file
 */

/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v3_tiling.cpp
 * \brief LogSoftmaxV3 tiling source file
 */

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_util.h"
#include "log/log.h"

#include <algorithm>
#include <cstdint>
#include <cstddef>

#include "../op_kernel/log_softmax_v3_tiling_data.h"
#include "../op_kernel/log_softmax_v3_tiling_key.h"

namespace optiling {

struct LogSoftmaxV3CompileInfo {};

constexpr uint64_t TILING_KEY_FP16 = 1;
constexpr uint64_t TILING_KEY_FP32 = 2;
// 先关掉 BF16
// constexpr uint64_t TILING_KEY_BF16 = 3;

class LogSoftmaxV3Tiling {
public:
    explicit LogSoftmaxV3Tiling(gert::TilingContext *context) : tilingCtx_(context) {}
    ge::graphStatus Run();

private:
    ge::graphStatus SetTilingKey();
    ge::graphStatus DoTiling();
    ge::graphStatus GetAxisFromAttrs(size_t rank, int32_t &axis) const;

private:
    gert::TilingContext *tilingCtx_{nullptr};
    ge::DataType dataType_{ge::DT_UNDEFINED};
};

ge::graphStatus LogSoftmaxV3Tiling::SetTilingKey()
{
    auto *inputDesc = tilingCtx_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, inputDesc);
    dataType_ = inputDesc->GetDataType();

    uint64_t tilingKey = 0;
    if (dataType_ == ge::DT_FLOAT16) {
        tilingKey = TILING_KEY_FP16;
    } else if (dataType_ == ge::DT_FLOAT) {
        tilingKey = TILING_KEY_FP32;
    } else {
        // 目前先只支持 FP16 / FP32
        OP_LOGE(tilingCtx_, "LogSoftmaxV3 only supports fp16/fp32 in custom op.");
        return ge::GRAPH_FAILED;
    }

    tilingCtx_->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static inline bool IsValidDim(int64_t d)
{
    return d > 0;
}

/**
 * 真实情况：
 *   op_api 侧传入的是 aclIntArray* dimList：
 *
 *   struct aclIntArray {
 *       int64_t size;
 *       int64_t *data;
 *   };
 *
 *   ADD_TO_LAUNCHER_LIST_AICORE(LogSoftmaxV3, ..., OP_ATTR(dimList));
 *
 * tiling 侧的 RuntimeAttrs::GetAttrPointer<int64_t>(0) 返回的是
 *   reinterpret_cast<int64_t*>(aclIntArray*)
 *
 * 也就是：
 *   p64[0] = size
 *   p64[1] = (int64_t)data 指针值
 *
 * 所以 axis = ((int64_t*)p64[1])[0]
 */
ge::graphStatus LogSoftmaxV3Tiling::GetAxisFromAttrs(size_t rank, int32_t &axis) const
{
    auto *attrs = tilingCtx_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, attrs);

    // 目前 LogSoftmaxV3 只有一个 attr：axes(listint) / dimList(aclIntArray*)
    // 直接取 index=0
    const int64_t *p64 = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, p64);

    // p64[0] = size, p64[1] = data 指针（reinterpret 成 uintptr_t）
    int64_t size = p64[0];
    if (size <= 0) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV3: aclIntArray size invalid: %ld.", size);
        return ge::GRAPH_FAILED;
    }

    uintptr_t dataAddr = static_cast<uintptr_t>(p64[1]);
    auto *axesData = reinterpret_cast<int64_t *>(dataAddr);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, axesData);

    int64_t axis64 = axesData[0]; // 目前只支持单轴
    // 允许负轴
    if (axis64 < 0) {
        axis64 += static_cast<int64_t>(rank);
    }
    if (axis64 < 0 || axis64 >= static_cast<int64_t>(rank)) {
        OP_LOGE(tilingCtx_,
                "LogSoftmaxV3: axis %ld out of range [0, %zu).",
                axis64, rank);
        return ge::GRAPH_FAILED;
    }

    axis = static_cast<int32_t>(axis64);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxV3Tiling::DoTiling()
{
    // 1) 输入 shape
    auto *shapeHandle = tilingCtx_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, shapeHandle);

    // 和 add_example 一样，直接用 StorageShape / OriginShape 均可，只要和 kernel 展平方式一致
    gert::Shape inputShape = shapeHandle->GetOriginShape();

    const size_t rank = static_cast<size_t>(inputShape.GetDimNum());
    if (rank == 0) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV3: rank must > 0.");
        return ge::GRAPH_FAILED;
    }

    // 2) 从 attrs 里解析 axis
    int32_t axis = -1;
    auto ret = GetAxisFromAttrs(rank, axis);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // 3) outer / axisSize / inner
    int64_t outerSize = 1;
    for (int32_t i = 0; i < axis; ++i) {
        int64_t d = inputShape.GetDim(i);
        if (!IsValidDim(d)) {
            OP_LOGE(tilingCtx_, "LogSoftmaxV3: invalid dim %ld at %d.", d, i);
            return ge::GRAPH_FAILED;
        }
        outerSize *= d;
    }

    int64_t axisSize = inputShape.GetDim(axis);
    if (!IsValidDim(axisSize)) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV3: axis dim must > 0, got %ld.", axisSize);
        return ge::GRAPH_FAILED;
    }

    int64_t innerSize = 1;
    for (size_t i = static_cast<size_t>(axis) + 1; i < rank; ++i) {
        int64_t d = inputShape.GetDim(static_cast<int32_t>(i));
        if (!IsValidDim(d)) {
            OP_LOGE(tilingCtx_, "LogSoftmaxV3: invalid dim %ld at %zu.", d, i);
            return ge::GRAPH_FAILED;
        }
        innerSize *= d;
    }

    int64_t totalSize  = outerSize * axisSize * innerSize;
    int64_t totalLines = outerSize * innerSize;
    if (totalLines <= 0) {
        totalLines = 1;
    }

    // 4) core 分配（参考 add_example 的思路）
    auto platformInfo = platform_ascendc::PlatformAscendC(tilingCtx_->GetPlatformInfo());
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    uint32_t needCoreNum = static_cast<uint32_t>(std::min<int64_t>(totalLines, coreNum));
    if (needCoreNum == 0) {
        needCoreNum = 1;
    }

    // 5) 写 tiling data
    auto *tilingData = tilingCtx_->GetTilingData<LogSoftmaxV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, tilingData);

    tilingData->totalSize   = totalSize;
    tilingData->outerSize   = outerSize;
    tilingData->axisSize    = axisSize;
    tilingData->innerSize   = innerSize;
    tilingData->needCoreNum = needCoreNum;
    tilingData->axis        = axis;

    tilingCtx_->SetBlockDim(needCoreNum);

    // workspace = 0（目前 kernel 不用 workspace）
    size_t *workspaceSizes = tilingCtx_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, workspaceSizes);
    workspaceSizes[0] = 0;

    OP_LOGD(tilingCtx_,
            "LogSoftmaxV3 tiling done. total=%ld outer=%ld axisSize=%ld inner=%ld lines=%ld cores=%u axis=%d",
            totalSize, outerSize, axisSize, innerSize, totalLines, needCoreNum, axis);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxV3Tiling::Run()
{
    auto ret = SetTilingKey();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    return DoTiling();
}

static ge::graphStatus TilingLogSoftmaxV3(gert::TilingContext *context)
{
    LogSoftmaxV3Tiling obj(context);
    return obj.Run();
}

static ge::graphStatus TilingPrepare4LogSoftmaxV3([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LogSoftmaxV3)
    .Tiling(TilingLogSoftmaxV3)
    .TilingParse<LogSoftmaxV3CompileInfo>(TilingPrepare4LogSoftmaxV3);

} // namespace optiling
