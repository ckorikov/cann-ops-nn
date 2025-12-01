#ifndef SIGMOID_H
#define SIGMOID_H

#include "kernel_operator.h"
#include <type_traits>

#ifdef ASCENDC_ASSERT
#undef ASCENDC_ASSERT
#endif

#include "kernel_tiling/kernel_tiling.h"
#include "sigmoid_tiling_key.h"
#include "sigmoid_tiling_data.h"


// 缓冲区数量
constexpr int32_t BUFFER_NUM = 2;
// FP32类型下，exp函数的最大输入值，用于裁剪
constexpr float NEG_LN_FP32_MAX = -89;
// FP16类型下，exp函数的最大输入值，用于裁剪
constexpr half NEG_LN_FP16_MAX = -12;

#if defined(HIGH_PERFORMANCE) && HIGH_PERFORMANCE == 1
    constexpr bool is_high_perf = true;
#else
    constexpr bool is_high_perf = false;
#endif


template<int SOC_VERSION>
class KernelSigmoid {
public:
    __aicore__ inline KernelSigmoid() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                uint32_t smallCoreDataNum,
                                uint32_t bigCoreDataNum,
                                uint32_t finalBigTileNum,
                                uint32_t finalSmallTileNum,
                                uint32_t tileDataNum,
                                uint32_t smallTailDataNum,
                                uint32_t bigTailDataNum,
                                uint32_t tailBlockNum)
    {
        ASSERT(AscendC::GetBlockNum() != 0);
        uint32_t coreNum = AscendC::GetBlockIdx();
        uint32_t globalOffset = bigCoreDataNum * coreNum;
        this->tileDataNum = tileDataNum;

        if (coreNum < tailBlockNum) {
            coreDataNum = bigCoreDataNum;
            tileNum = finalBigTileNum;
            tailDataNum = bigTailDataNum;
        } else {
            coreDataNum = smallCoreDataNum;
            tileNum = finalSmallTileNum;
            tailDataNum = smallTailDataNum;
            globalOffset -= (bigCoreDataNum - smallCoreDataNum) * (coreNum - tailBlockNum);
        }

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + globalOffset, coreDataNum);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + globalOffset, coreDataNum);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileDataNum * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileDataNum * sizeof(DTYPE_Y));

        
        
        // 分配临时Buffer逻辑
        if constexpr (is_high_perf && SOC_VERSION == ((uint32_t)platform_ascendc::SocVersion::ASCEND310P) ){ 
            // 310P 高性能模式 (Poly拟合)
            if constexpr (std::is_same_v<DTYPE_X, float16_t>){
                pipe.InitBuffer(tmpForPloy1, tileDataNum * sizeof(float16_t));
                pipe.InitBuffer(tmpForPloy2, tileDataNum * sizeof(float16_t));
            } else {
                pipe.InitBuffer(tmpForPloy1, tileDataNum * sizeof(float)); 
                pipe.InitBuffer(tmpForPloy2, tileDataNum * sizeof(float));
            }
            // bf16需要额外分配用于cast的buffer
            if constexpr (std::is_same_v<DTYPE_X, bfloat16_t>){
                pipe.InitBuffer(tmpForCast, tileDataNum * sizeof(float)); 
            }
        } else if constexpr (std::is_same_v<DTYPE_X, bfloat16_t> || 
            (!is_high_perf && std::is_same_v<DTYPE_X, float16_t> &&
            (SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND310P || 
            SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND910 || 
            SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND910B || 
            SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND910_93))) { 
            // 这里的条件包含了 bf16，或者特定情况下的 fp16，都需要 cast 为 float 计算
            pipe.InitBuffer(tmpForCast, tileDataNum * sizeof(float));
            pipe.InitBuffer(tmpCommon, tileDataNum * sizeof(float));
            ones_float = tmpCommon.Get<float>();
            constexpr float one_val = 1.0;
            AscendC::Duplicate(ones_float, one_val, tileDataNum); // 初始化浮点数 1.0, 用于最后取倒数

        } else { 
            // 直接使用原类型计算 (fp16 / fp32)
            pipe.InitBuffer(tmpCommon, tileDataNum * sizeof(DTYPE_X));
            ones = tmpCommon.Get<DTYPE_X>();
            constexpr DTYPE_X one_val = 1.0;
            AscendC::Duplicate(ones, one_val, tileDataNum);
        }
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum; ++i) {
            processDataNum = (i == tileNum - 1) ? tailDataNum : tileDataNum;
            CopyIn(i);

            if constexpr (is_high_perf && SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND310P) { 
                ComputePoly();
            } else {
                ComputeStandard();
            }
            CopyOut(i);
        }
    }

private:
    
    // 多项式拟合计算
    __aicore__ inline void ComputePoly()
    {
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();

        // ----------------------------------------------------------------------
        // 分支 1: 输入为 bfloat16_t，内部强制转为 float 计算
        // ----------------------------------------------------------------------
        if constexpr (std::is_same_v<DTYPE_X, bfloat16_t>) {
            // 【关键】在此分支内定义 float 类型的临时 Tensor，避免类型推导冲突
            // 获取 Cast 用的 buffer
            AscendC::LocalTensor<float> castTensor = tmpForCast.Get<float>();
            // 获取计算用的临时 Tensor (float)
            AscendC::LocalTensor<float> tmpTensor1 = tmpForPloy1.Get<float>();
            AscendC::LocalTensor<float> tmpTensor2 = tmpForPloy2.Get<float>();

            // 多项式系数 (直接定义为 float)
            constexpr float POLY_A = 0.229270815f;
            constexpr float POLY_B = -0.0102459298f;
            constexpr float POLY_C = 0.000207697530f;
            constexpr float POLY_D = 0.5f;
            constexpr float POLY_0 = 0.0f;
            constexpr float POLY_1 = 1.0f;

            // 1. Cast: bf16 -> float
            AscendC::Cast(castTensor, xLocal, AscendC::RoundMode::CAST_NONE, processDataNum);
            
            // 2. 计算流程 (全部使用 float 类型的 castTensor 和 tmpTensor)
            // x2 = x*x
            AscendC::Mul(tmpTensor1, castTensor, castTensor, processDataNum);
            // tmpTensor2 = x2
            AscendC::Adds(tmpTensor2, tmpTensor1, POLY_0, processDataNum);
            // cx2 = c*x2
            AscendC::Muls(tmpTensor1, tmpTensor1, POLY_C, processDataNum);
            // b + cx2
            AscendC::Adds(tmpTensor1, tmpTensor1, POLY_B, processDataNum);
            // x2*(b+cx2)
            AscendC::Mul(tmpTensor2, tmpTensor1, tmpTensor2, processDataNum);
            // a + x2*(b+cx2)
            AscendC::Adds(tmpTensor2, tmpTensor2, POLY_A, processDataNum);
            // x*(a+...)
            AscendC::Mul(tmpTensor2, castTensor, tmpTensor2, processDataNum);
            // +d
            AscendC::Adds(tmpTensor2, tmpTensor2, POLY_D, processDataNum);
            // clamp [0,1]
            AscendC::Mins(tmpTensor2, tmpTensor2, POLY_1, processDataNum);
            AscendC::Maxs(tmpTensor2, tmpTensor2, POLY_0, processDataNum);

            // 3. 结果 Cast 回 bf16
            AscendC::Cast(yLocal, tmpTensor2, AscendC::RoundMode::CAST_NONE, processDataNum);
        } 
        // ----------------------------------------------------------------------
        // 分支 2: 输入为 float 或 half，直接使用原始类型 DTYPE_X 计算
        // ----------------------------------------------------------------------
        else {
            // 【关键】在此分支内定义 DTYPE_X 类型的临时 Tensor
            // 这样编译器检查此分支时，Mul(DTYPE_X, DTYPE_X) 总是合法的
            AscendC::LocalTensor<DTYPE_X> tmpTensor1 = tmpForPloy1.Get<DTYPE_X>();
            AscendC::LocalTensor<DTYPE_X> tmpTensor2 = tmpForPloy2.Get<DTYPE_X>();

            // 多项式系数 (转为 DTYPE_X)
            constexpr DTYPE_X POLY_A = DTYPE_X(0.229270815f);
            constexpr DTYPE_X POLY_B = DTYPE_X(-0.0102459298f);
            constexpr DTYPE_X POLY_C = DTYPE_X(0.000207697530f);
            constexpr DTYPE_X POLY_D = DTYPE_X(0.5f);
            constexpr DTYPE_X POLY_0 = DTYPE_X(0.0f);
            constexpr DTYPE_X POLY_1 = DTYPE_X(1.0f);

            // 计算流程 (直接使用 xLocal)
            // x2 = x*x
            AscendC::Mul(tmpTensor1, xLocal, xLocal, processDataNum);
            // tmpTensor2 = x2
            AscendC::Adds(tmpTensor2, tmpTensor1, POLY_0, processDataNum);
            // cx2 = c*x2
            AscendC::Muls(tmpTensor1, tmpTensor1, POLY_C, processDataNum);
            // b + cx2
            AscendC::Adds(tmpTensor1, tmpTensor1, POLY_B, processDataNum);
            // x2*(b+cx2)
            AscendC::Mul(tmpTensor2, tmpTensor1, tmpTensor2, processDataNum);
            // a + x2*(b+cx2)
            AscendC::Adds(tmpTensor2, tmpTensor2, POLY_A, processDataNum);
            // x*(a+...)
            AscendC::Mul(tmpTensor2, xLocal, tmpTensor2, processDataNum);
            // +d
            AscendC::Adds(tmpTensor2, tmpTensor2, POLY_D, processDataNum);
            // clamp [0,1]
            AscendC::Mins(tmpTensor2, tmpTensor2, POLY_1, processDataNum);
            AscendC::Maxs(yLocal, tmpTensor2, POLY_0, processDataNum);
        }

        outQueueY.EnQue<DTYPE_Y>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    // 标准 Sigmoid 计算 (1 / (1 + exp(-x)))
    __aicore__ inline void ComputeStandard()
    {
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();

        // 处理 bf16 情况
        if constexpr (std::is_same_v<DTYPE_X, bfloat16_t> || 
            (!is_high_perf && std::is_same_v<DTYPE_X, float16_t> &&
            (SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND310P || 
            SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND910 || 
            SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND910B || 
            SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND910_93))) {
            // 获取 float 类型的临时 buffer
            AscendC::LocalTensor<float> computeTensor = tmpForCast.Get<float>();
            
            // 1. Cast 输入 bf16 -> float
            AscendC::Cast(computeTensor, xLocal, AscendC::RoundMode::CAST_NONE, processDataNum);

            // 2. 910 平台的 Clip 逻辑 (在 float 下做)
            if constexpr (SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND910) {
                AscendC::Maxs(computeTensor, computeTensor, NEG_LN_FP32_MAX, processDataNum);
            }

            // 3. 计算 Sigmoid (float)
            // x = -x
            AscendC::Muls(computeTensor, computeTensor, -1.0f, processDataNum);
            // x = exp(x)
            AscendC::Exp(computeTensor, computeTensor, processDataNum);
            // x = x + 1
            AscendC::Adds(computeTensor, computeTensor, 1.0f, processDataNum);
            // y = 1 / x (使用 ones_float)
            AscendC::Div(computeTensor, ones_float, computeTensor, processDataNum);

            // 4. Cast 输出 float -> bf16
            AscendC::Cast(yLocal, computeTensor, AscendC::RoundMode::CAST_NONE, processDataNum);

        } else {
            // 类型不变
            DTYPE_X n_one_val = -1.0;
            DTYPE_X one_val = 1.0;

            if constexpr (SOC_VERSION == (uint32_t)platform_ascendc::SocVersion::ASCEND910) {
                DTYPE_X ln_res_val = NEG_LN_FP16_MAX;
                if constexpr (std::is_same_v<DTYPE_X, float>) {
                    ln_res_val = NEG_LN_FP32_MAX;
                }
                AscendC::Maxs(xLocal, xLocal, ln_res_val, processDataNum);
            }

            AscendC::Muls(xLocal, xLocal, n_one_val, processDataNum);
            AscendC::Exp(xLocal, xLocal, processDataNum);
            AscendC::Adds(xLocal, xLocal, one_val, processDataNum);
            AscendC::Div(yLocal, ones, xLocal, processDataNum);
        }

        outQueueY.EnQue<DTYPE_Y>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        AscendC::DataCopy(xLocal, xGm[progress * tileDataNum], processDataNum);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<DTYPE_Y> yLocal = outQueueY.DeQue<DTYPE_Y>();
        AscendC::DataCopy(yGm[progress * tileDataNum], yLocal, processDataNum);
        outQueueY.FreeTensor(yLocal);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpCommon;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpForPloy1; 
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpForPloy2;
    // 专门用于类型转换的 buffer (bf16/fp16 -> float)
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpForCast;
    
    // ones_float 用于 需要类型转换 计算路径中的 1.0 (float)
    AscendC::LocalTensor<float> ones_float;
    // ones 用于 保持原类型 计算路径中的 1.0
    AscendC::LocalTensor<DTYPE_X> ones;
    
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    
    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};

#endif