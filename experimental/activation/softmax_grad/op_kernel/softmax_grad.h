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
 * \file softmax_grad.h
 * \brief SoftmaxGrad aicore kernel head file
 */

#ifndef SOFTMAX_GRAD_H
#define SOFTMAX_GRAD_H

#pragma once
#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "softmax_grad_tiling_data.h"

namespace SoftmaxGrad {

template <typename T>
class SoftmaxGradND {
public:
    __aicore__ inline SoftmaxGradND() {}

    __aicore__ inline void Init(GM_ADDR softmax,
                               GM_ADDR gradSoftmax,
                               GM_ADDR gradX,
                               GM_ADDR /*workspace*/,
                               const SoftmaxGradTilingData* tiling)
    {
        tiling_ = tiling;
        batchSize_ = static_cast<int64_t>(tiling_->batchSize);
        lastDim_   = static_cast<int64_t>(tiling_->lastDimSize);
        tileSize_  = static_cast<int64_t>(tiling_->tileSize);
        if (tileSize_ <= 0) tileSize_ = kTileElems;
        if (tileSize_ > kTileElems) tileSize_ = kTileElems; // kernel 固定 1024 buffer

        int64_t total = batchSize_ * lastDim_;
        softmaxGm_.SetGlobalBuffer((__gm__ T*)softmax, total);
        dyGm_.SetGlobalBuffer((__gm__ T*)gradSoftmax, total);
        dxGm_.SetGlobalBuffer((__gm__ T*)gradX, total);

        // UB：2*T + 2*float + reduce 临时
        pipe_.InitBuffer(bufT_,   2 * kTileElems * sizeof(T));
        pipe_.InitBuffer(bufFp32_,2 * kTileElems * sizeof(float));
        pipe_.InitBuffer(bufRed_, (kReduceRepeat + 8) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t coreIdx = static_cast<int64_t>(GetBlockIdx());
        int64_t coreNum = static_cast<int64_t>(tiling_->needCoreNum);
        if (coreNum <= 0) coreNum = 1;

        int64_t rowsPerCore = (batchSize_ + coreNum - 1) / coreNum;
        int64_t rowStart = coreIdx * rowsPerCore;
        int64_t rowEnd = rowStart + rowsPerCore;
        if (rowEnd > batchSize_) rowEnd = batchSize_;
        if (rowStart >= rowEnd) return;

        for (int64_t row = rowStart; row < rowEnd; ++row) {
            ComputeOneRow(row);
        }
    }

private:
    static constexpr int64_t kTileElems    = 1024; // 固定 1024
    static constexpr uint32_t kMaskFp32    = 64;   // float 的 WholeReduceSum 常用 mask
    static constexpr uint32_t kReduceRepeat= static_cast<uint32_t>(kTileElems / kMaskFp32); // 16
    static constexpr uint32_t kSrcRepStride64 = 8; // 64 float = 256B = 8 * 32B block

    __aicore__ inline void LoadTile(int64_t base, uint32_t valid,
                                   LocalTensor<T>& yLocal,
                                   LocalTensor<T>& dyLocal)
    {
        // 先清零，尾部 padding 保证规约正确
        Duplicate(yLocal, (T)0, kTileElems);
        Duplicate(dyLocal,(T)0, kTileElems);

        if (valid > 0) {
            DataCopy(yLocal,  softmaxGm_[base], valid);
            DataCopy(dyLocal, dyGm_[base],      valid);
        }
    }

    __aicore__ inline float ReduceSumTileFp32(LocalTensor<float>& vFp32,
                                              LocalTensor<float>& tmp,
                                              LocalTensor<float>& out1)
    {
        // vFp32 长度固定 1024（尾部已 padding 0）
        WholeReduceSum(tmp,  vFp32, kMaskFp32, kReduceRepeat,
                       /*dstRepStride*/1, /*srcBlkStride*/1, /*srcRepStride*/kSrcRepStride64);

        // tmp 长度 16，再 reduce 一次得到 1 个标量
        // mask=16 => 16 float = 64B => 2 blocks
        WholeReduceSum(out1, tmp, kReduceRepeat, 1,
                       /*dstRepStride*/1, /*srcBlkStride*/1, /*srcRepStride*/2);

        return out1.GetValue(0);
    }

    __aicore__ inline void ComputeOneRow(int64_t row)
    {
        LocalTensor<T> tBuf  = bufT_.Get<T>();
        LocalTensor<T> yLocal  = tBuf;
        LocalTensor<T> dyLocal = tBuf[kTileElems];

        LocalTensor<float> fBuf = bufFp32_.Get<float>();
        LocalTensor<float> yFp32  = fBuf;
        LocalTensor<float> dyFp32 = fBuf[kTileElems];

        LocalTensor<float> rBuf = bufRed_.Get<float>();
        LocalTensor<float> tmp16 = rBuf;               // 至少 16
        LocalTensor<float> out1  = rBuf[kReduceRepeat]; // 1 个标量位

        const int64_t rowBase = row * lastDim_;

        // -------- pass1: s = sum(dy * y) --------
        float s = 0.0f;
        for (int64_t off = 0; off < lastDim_; off += tileSize_) {
            uint32_t valid = static_cast<uint32_t>(lastDim_ - off);
            if (valid > static_cast<uint32_t>(tileSize_)) valid = static_cast<uint32_t>(tileSize_);

            LoadTile(rowBase + off, valid, yLocal, dyLocal);

            if constexpr (!std::is_same_v<T, float>) {
                Cast(yFp32,  yLocal,  RoundMode::CAST_NONE, kTileElems);
                Cast(dyFp32, dyLocal, RoundMode::CAST_NONE, kTileElems);
            } else {
                // T=float 时，直接当作 float 用
                DataCopy(yFp32,  yLocal,  kTileElems);
                DataCopy(dyFp32, dyLocal, kTileElems);
            }

            Mul(dyFp32, dyFp32, yFp32, kTileElems); // dyFp32 = dy*y
            s += ReduceSumTileFp32(dyFp32, tmp16, out1);
        }

        // -------- pass2: dx = y*(dy - s) --------
        for (int64_t off = 0; off < lastDim_; off += tileSize_) {
            uint32_t valid = static_cast<uint32_t>(lastDim_ - off);
            if (valid > static_cast<uint32_t>(tileSize_)) valid = static_cast<uint32_t>(tileSize_);

            LoadTile(rowBase + off, valid, yLocal, dyLocal);

            if constexpr (!std::is_same_v<T, float>) {
                Cast(yFp32,  yLocal,  RoundMode::CAST_NONE, kTileElems);
                Cast(dyFp32, dyLocal, RoundMode::CAST_NONE, kTileElems);
            } else {
                DataCopy(yFp32,  yLocal,  kTileElems);
                DataCopy(dyFp32, dyLocal, kTileElems);
            }

            Adds(dyFp32, dyFp32, -s, kTileElems);   // dy = dy - s
            Mul(dyFp32, dyFp32, yFp32, kTileElems); // dx = y*(dy - s)

            if constexpr (!std::is_same_v<T, float>) {
                Cast(dyLocal, dyFp32, RoundMode::CAST_ROUND, kTileElems);
                DataCopy(dxGm_[rowBase + off], dyLocal, valid);
            } else {
                // float：直接写回
                DataCopy(dxGm_[rowBase + off], dyFp32, valid);
            }
        }
    }

private:
    const SoftmaxGradTilingData* tiling_{nullptr};
    int64_t batchSize_{0};
    int64_t lastDim_{0};
    int64_t tileSize_{kTileElems};

    GlobalTensor<T> softmaxGm_;
    GlobalTensor<T> dyGm_;
    GlobalTensor<T> dxGm_;

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> bufT_;
    TBuf<QuePosition::VECCALC> bufFp32_;
    TBuf<QuePosition::VECCALC> bufRed_;
};

} // namespace SoftmaxGrad

#endif // SOFTMAX_GRAD_H
