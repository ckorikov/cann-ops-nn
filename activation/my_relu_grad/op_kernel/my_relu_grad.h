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
 * \file my_relu_grad.h
 * \brief
 */

#ifndef MY_RELU_GRAD_H
#define MY_RELU_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "my_relu_grad_tiling_data.h"
#include "my_relu_grad_tiling_key.h"

namespace MyReluGrad {

using namespace AscendC;
using bfloat16_t = AscendC::bfloat16_t;
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t ONE_REPEAT_SIZE = 256;

template <typename T>
class KernelMyReluGrad {
public:
    __aicore__ inline KernelMyReluGrad(){};

    __aicore__ inline void Init(
        GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out,uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueC, inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::GlobalTensor<T> gradGm;
    AscendC::GlobalTensor<T> selfGm;
    AscendC::GlobalTensor<T> outGm;
    // 为 Cast 操作定义一个专用的 TBuffer，使内存管理更清晰
    //AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf,tmpHalfBuf1, tmpHalfBuf2, tmpHalfBuf3;
    AscendC::TQue<AscendC::QuePosition::VECCALC, 1> calcQueue;
    AscendC::TQue<AscendC::QuePosition::VECCALC, 1> tmpQueue; // 专用于 half 临时变量
 
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};



template <typename T>
__aicore__ inline void KernelMyReluGrad<T>::Init(
    GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
    uint64_t tailBlockNum)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = bigCoreDataNum * AscendC::GetBlockIdx();
    this->tileDataNum = tileDataNum;

    if (coreId < tailBlockNum) {
        this->coreDataNum = bigCoreDataNum;
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
    } else {
        this->coreDataNum = smallCoreDataNum;
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (AscendC::GetBlockIdx() - tailBlockNum);
    }

    gradGm.SetGlobalBuffer((__gm__ T*)gradOutput + globalBufferIndex, this->coreDataNum);
    selfGm.SetGlobalBuffer((__gm__ T*)self + globalBufferIndex, this->coreDataNum); 
    outGm.SetGlobalBuffer((__gm__ T*)out + globalBufferIndex, this->coreDataNum);

    uint32_t tileDataNumAlign256 = (this->tileDataNum + ONE_REPEAT_SIZE-1 ) / ONE_REPEAT_SIZE * ONE_REPEAT_SIZE; // 向上对齐到256字节

    // 为输入队列分配内存
    pipe.InitBuffer(inQueueC, BUFFER_NUM, tileDataNumAlign256); // grad_output
    pipe.InitBuffer(inQueueX, BUFFER_NUM, tileDataNumAlign256); // self

    // 为输出队列分配内存
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(T));
    
    //pipe.InitBuffer(calcQueue, 2, this->tileDataNum * sizeof(T)); 

    if constexpr(std::is_same_v(T,bfloat16_t)){
        pipe.InitBuffer(calcQueue, 4* this->tileDataNum * sizeof(float)); 
        pipe.InitBuffer(tmpQueue, 2* this->tileDataNum * sizeof(float)); 
    }
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>){
        pipe.InitBuffer(calcQueue, 2* this->tileDataNum * sizeof(float)); 
    }
    if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>){
        pipe.InitBuffer(calcQueue, 4* this->tileDataNum * sizeof(half)); 
        pipe.InitBuffer(tmpQueue, 2* this->tileDataNum * sizeof(half)); 
    }
    if constexpr(std::is_same_v(T,int32_t)){
        pipe.InitBuffer(calcQueue, 4* this->tileDataNum * sizeof(int32_t)); 
        
    }


    // 只有在需要 Cast 的整数路径下，才为临时 half 缓冲区分配内存
    if constexpr (! (std::is_same_v<T, float> || std::is_same_v<T, half>) ) {
        pipe.InitBuffer(tmpQueue, 3, this->tileDataNum * sizeof(half)); // 3个 half 缓冲区
    }
}


template <typename T>
__aicore__ inline void KernelMyReluGrad<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> gradLocal = inQueueC.AllocTensor<T>();
    AscendC::LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();

    AscendC::DataCopy(gradLocal, gradGm[progress * this->tileDataNum], this->processDataNum);
    AscendC::DataCopy(xLocal, selfGm[progress * this->tileDataNum], this->processDataNum);

    inQueueC.EnQue(gradLocal);
    inQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void KernelMyReluGrad<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> yLocal = outQueueY.DeQue<T>();
    AscendC::DataCopy(outGm[progress * this->tileDataNum], yLocal, this->processDataNum);
    outQueueY.FreeTensor(yLocal);
}


template <typename T>
__aicore__ inline void KernelMyReluGrad<T>::Compute(int32_t progress)
{
    // 从输入队列中取出当前Tile的数据
    AscendC::LocalTensor<T> gradLocal = inQueueC.DeQue<T>();
    AscendC::LocalTensor<T> selfLocal = inQueueX.DeQue<T>();
    AscendC::LocalTensor<T> outLocal = outQueueY.AllocTensor<T>();

    // ===================================================================================
    // ==  路径1: 原生浮点类型 (float, half)
    // ==  此路径直接使用硬件原生指令，性能最高。
    // ===================================================================================
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>){
        // 分配一个临时的掩码张量
        //AscendC::LocalTensor<T> maskLocal = inQueueC.AllocTensor<T>();
        AscendC::LocalTensor<uint8_t> maskLocal = calcQueue.AllocTensor<uint8_t>();
        //AscendC::LocalTensor<T> zeroTensor = calcBuf.Get<T>();
        AscendC::LocalTensor<T> zeroTensor = calcQueue.AllocTensor<T>();
        // 将标量零值扩展到整个 zeroTensor
        AscendC::Duplicate(zeroTensor, (T)0, this->processDataNum);
        // 步骤 1: 在原生浮点类型上执行 > 0 比较，生成掩码
        AscendC::Compare(maskLocal, selfLocal, zeroTensor, AscendC::CMPMODE::GT, this->processDataNum);

        // 步骤 2: 使用 Select 指令根据掩码选择结果
        // 逻辑: outLocal = (mask) ? gradLocal : 0
        AscendC::Select(outLocal, maskLocal, gradLocal, (T)0, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
        
        // 释放临时的掩码张量
        calcQueue.FreeTensor(maskLocal);
        calcQueue.FreeTensor(zeroTensor);

    // ===================================================================================
    // ==  路径2: 整数类型 (int32_t, int8_t, uint8_t)
    // ==  此路径通过将整数临时转换为 half 类型来绕过硬件限制。
    // ===================================================================================
    }
    else if constexpr(std::is_same_v<T, bfloat16_t>){

        AscendC::LocalTensor<float> selfFloatLocal = tmpQueue.AllocTensor<float>();
        AscendC::LocalTensor<float> gradFloatLocal = tmpQueue.AllocTensor<float>();

        AscendC::Cast(selfFloatLocal,selfLocal,AscendC::RoundMode::CAST_NONE,this->processDataNum);
        AscendC::Cast(gradFloatLocal,gradLocal,AscendC::RoundMode::CAST_NONE,this->processDataNum);
        float zero_val = static_cast<float>(0);
        float help_min = pow(2,-126);    // 2^(-126)
        float help_rec_one =pow(2,-38);   // 2^38
        float help_rec_sec =pow(2,-44);   // 2^44

        Ascend::LocalTensor<float>help_min_tensor=calcQueue.AllocTensor<float>();
        Ascend::LocalTensor<float>help_rec_one_tensor=calcQueue.AllocTensor<float>();
        Ascend::LocalTensor<float>help_rec_sec_tensor=calcQueue.AllocTensor<float>();
        Ascend::LocalTensor<float>zero_tensor=calcQueue.AllocTensor<float>();
        
        Duplicate(help_min_tensor, help_min, this->processDataNum);
        Duplicate(help_rec_one_tensor, help_rec_one, this->processDataNum);
        Duplicate(help_rec_sec_tensor, help_rec_sec, this->processDataNum); 
        Duplicate(zero_tensor, zero_val, this->processDataNum);

        Ascend::LocalTensor<float>tmp_min;
        Ascend::LocalTensor<float>tmp_max;
        Ascend::LocalTensor<float>tmp_ans;
        Ascend::LocalTensor<float>ans;
        Ascend::Min(tmp_min,selfFloatLocal,help_min_tensor,this->processDataNum);
        Ascend::Max(tmp_max,tmp_min,zero_tensor,this->processDataNum);
        Ascend::Mul(tmp_ans,tmp_max,help_rec_one_tensor,this->processDataNum);
        Ascend::Mul(tmp_ans,tmp_ans,help_rec_sec_tensor,this->processDataNum);
        Ascend::Mul(ans,tmp_ans,help_rec_sec_tensor,this->processDataNum); 
        Ascend::Mul(ans,ans,gradFloatLocal,this->processDataNum); 
        
        AscendC::Cast(outLocal, ans, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        calcQueue.FreeTensor(help_min_tensor);
        calcQueue.FreeTensor(help_rec_one_tensor);
        calcQueue.FreeTensor(help_rec_sec_tensor);
        calcQueue.FreeTensor(zero_tensor);
        tmpQueue.FreeTensor(selfFloatLocal);
        tmpQueue.FreeTensor(gradFloatLocal);


    } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>){
        
        AscendC::LocalTensor<half> selfHalfLocal = tmpQueue.AllocTensor<half>();
        AscendC::LocalTensor<half> gradHalfLocal = tmpQueue.AllocTensor<half>();

        AscendC::Cast(selfHalfLocal,selfLocal,AscendC::RoundMode::CAST_NONE,this->processDataNum);
        AscendC::Cast(gradHalfLocal,gradLocal,AscendC::RoundMode::CAST_NONE,this->processDataNum);
        half zero_val = static_cast<float>(0);
        half help_min = pow(2,-24);    
        half help_rec_one =pow(2,12);  
        half help_rec_sec =help_rec_one;   

        Ascend::LocalTensor<half>help_min_tensor=calcQueue.AllocTensor<half>();
        Ascend::LocalTensor<half>help_rec_one_tensor=calcQueue.AllocTensor<half>();
        Ascend::LocalTensor<half>help_rec_sec_tensor=calcQueue.AllocTensor<half>();
        Ascend::LocalTensor<half>zero_tensor=calcQueue.AllocTensor<half>();
        
        Duplicate(help_min_tensor, help_min, this->processDataNum);
        Duplicate(help_rec_one_tensor, help_rec_one, this->processDataNum);
        Duplicate(help_rec_sec_tensor, help_rec_sec, this->processDataNum); 
        Duplicate(zero_tensor, zero_val, this->processDataNum);

        Ascend::LocalTensor<half>tmp_min;
        Ascend::LocalTensor<half>tmp_max;
        Ascend::LocalTensor<half>tmp_ans;
        Ascend::LocalTensor<half>ans;
        Ascend::Min(tmp_min,selfFloatLocal,help_min_tensor,this->processDataNum);
        Ascend::Max(tmp_max,tmp_min,zero_tensor,this->processDataNum);
        Ascend::Mul(tmp_ans,tmp_max,help_rec_one_tensor,this->processDataNum);
        Ascend::Mul(ans,tmp_ans,help_rec_sec_tensor,this->processDataNum); 
        Ascend::Mul(ans,ans,gradFloatLocal,this->processDataNum); 
        
        AscendC::Cast(outLocal, ans, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        calcQueue.FreeTensor(help_min_tensor);
        calcQueue.FreeTensor(help_rec_one_tensor);
        calcQueue.FreeTensor(help_rec_sec_tensor);
        calcQueue.FreeTensor(zero_tensor);
        tmpQueue.FreeTensor(selfFloatLocal);
        tmpQueue.FreeTensor(gradFloatLocal);
    }else{
        T zero_val = static_cast<float>(0);
        T help_min = 1;    
        T help_rec_one =1;  
        T help_rec_sec =1;   

        Ascend::LocalTensor<T>help_min_tensor=calcQueue.AllocTensor<T>();
        Ascend::LocalTensor<T>help_rec_one_tensor=calcQueue.AllocTensor<T>();
        Ascend::LocalTensor<T>help_rec_sec_tensor=calcQueue.AllocTensor<T>();
        Ascend::LocalTensor<T>zero_tensor=calcQueue.AllocTensor<T>();
        
        Duplicate(help_min_tensor, help_min, this->processDataNum);
        Duplicate(help_rec_one_tensor, help_rec_one, this->processDataNum);
        Duplicate(help_rec_sec_tensor, help_rec_sec, this->processDataNum); 
        Duplicate(zero_tensor, zero_val, this->processDataNum);

        Ascend::LocalTensor<T>tmp_min;
        Ascend::LocalTensor<T>tmp_max;
        Ascend::LocalTensor<T>tmp_ans;
        Ascend::LocalTensor<T>ans;
        Ascend::Min(tmp_min,selfFloatLocal,help_min_tensor,this->processDataNum);
        Ascend::Max(tmp_max,tmp_min,zero_tensor,this->processDataNum);
        Ascend::Mul(tmp_ans,tmp_max,help_rec_one_tensor,this->processDataNum);
        Ascend::Mul(ans,tmp_ans,help_rec_sec_tensor,this->processDataNum); 
        Ascend::Mul(outLocal,ans,gradFloatLocal,this->processDataNum); 
        
        calcQueue.FreeTensor(help_min_tensor);
        calcQueue.FreeTensor(help_rec_one_tensor);
        calcQueue.FreeTensor(help_rec_sec_tensor);
        calcQueue.FreeTensor(zero_tensor);
    }

    // 将最终计算结果放入输出队列
    outQueueY.EnQue<T>(outLocal);

    // 释放本轮次的输入Tensor
    inQueueC.FreeTensor(gradLocal);
    inQueueX.FreeTensor(selfLocal);
}


template <typename T>
__aicore__ inline void KernelMyReluGrad<T>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount - 1; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}

} // namespace MyReluGrad
#endif // MY_RELU_GRAD_H
