#include "kernel_operator.h"
#include <type_traits>
constexpr int32_t BUFFER_NUM = 2;

class KernelSigmoid{
    public:
    __aicore__ inline KernelSigmoid() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t smallCoreDataNum,
                                uint32_t bigCoreDataNum, uint32_t finalBigTileNum, 
                                uint32_t finalSmallTileNum, uint32_t tileDataNum, 
                                uint32_t smallTailDataNum, uint32_t bigTailDataNum, 
                                uint32_t tailBlockNum) 
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        uint32_t coreNum = AscendC::GetBlockIdx();
        uint32_t globalBufferIndex = bigCoreDataNum * AscendC::GetBlockIdx();
        this->tileDataNum = tileDataNum;
        if (coreNum < tailBlockNum) { 
          this->coreDataNum = bigCoreDataNum;
          this->tileNum = finalBigTileNum;
          this->tailDataNum = bigTailDataNum;
        }
        else { 
          this->coreDataNum = smallCoreDataNum;
          this->tileNum = finalSmallTileNum;
          this->tailDataNum = smallTailDataNum;
          globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (AscendC::GetBlockIdx() - tailBlockNum);
        }
        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + globalBufferIndex, this->coreDataNum);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + globalBufferIndex, this->coreDataNum);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_Y));
        pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
    }
	__aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum;
        this->processDataNum = this->tileDataNum;
        for (int32_t i = 0; i < loopCount; i++) {
            if (i == this->tileNum - 1) {
              this->processDataNum = this->tailDataNum;
            }
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }
private:
	__aicore__ inline void CopyIn(int32_t progress)
    {
		AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
		AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
		inQueueX.EnQue(xLocal);
    }
    template<class T> struct tag { using type = T; };
    constexpr auto pick()
    {
        //所有bf16类型都要cast为float计算
        if constexpr (std::is_same_v<DTYPE_X, bfloat16_t>) {
            return tag<float>{};
        }
        //910系列只要不是高性能模式，都转为float计算
        #if defined(HIGH_PERFORMANCE) && HIGH_PERFORMANCE != 1
        if (TILING_KEY_IS(3) || TILING_KEY_IS(4)) {
            return tag<float>{};
        }
        #endif
        return tag<DTYPE_X>{};

    }

    #define SELECT_COMPUTE_TYPE typename decltype(pick())::type
    using compute_t = SELECT_COMPUTE_TYPE;                 // 编译时就决定中间计算使用的类型
    using src_t   = DTYPE_X;                 // 输入原始类型
    using dst_t   = DTYPE_Y;

    __aicore__ inline void ComputeCore(AscendC::LocalTensor<compute_t>& xF32,
                                    AscendC::LocalTensor<compute_t>& yF32,
                                    int32_t                          count)
    {
        constexpr compute_t minus_one = -1.0f;
        constexpr compute_t one       =  1.0f;
        constexpr compute_t ln_res    =  -88.7f;
        if constexpr (TILING_KEY_IS(3)) {
            AscendC::Maxs(xF32, xF32, ln_res, count);
        }
        AscendC::Muls(xF32, xF32, minus_one, count);   // x = -x
        AscendC::Exp(xF32, xF32, count);               // x = exp(-x)
        AscendC::Adds(xF32, xF32, one, count);         // x = 1 + exp(-x)
        AscendC::Duplicate(yF32, one, count);          // y = 1
        AscendC::Div(yF32, yF32, xF32, count);         // y = 1 / (1 + exp(-x))
    }
    __aicore__ inline void ComputeCoreTinyOrNano(AscendC::LocalTensor<compute_t>& val,      // 输入 x，输出结果
                                       AscendC::LocalTensor<compute_t>& denom,    // 辅助 buffer
                                       int32_t count)
    {
        constexpr compute_t zero = 0.0f;
        constexpr compute_t one  = 1.0f;
        constexpr compute_t minus_one = -1.0f;

        // ---------------------------------------------------
        // 1. 计算分母部分: 1 + exp(-|x|)
        // ---------------------------------------------------
        
        // denom = |x|
        AscendC::Abs(denom, val, count);
        
        // denom = -|x|
        AscendC::Muls(denom, denom, minus_one, count);
        
        // denom = exp(-|x|)
        AscendC::Exp(denom, denom, count);
        
        // denom = 1 + exp(-|x|)  <--- 分母准备完毕
        AscendC::Adds(denom, denom, one, count);

        // ---------------------------------------------------
        // 2. 计算分子部分: exp(min(0, x))
        // 注意：这步会修改 val (即 x)，所以必须放在分母计算(需要用到x)之后
        // ---------------------------------------------------

        // val = min(x, 0)
        AscendC::Mins(val, val, zero, count);
        
        // val = exp(min(x, 0))   <--- 分子准备完毕
        AscendC::Exp(val, val, count);

        // ---------------------------------------------------
        // 3. 最终除法
        // ---------------------------------------------------
        
        // result = numerator / denominator
        AscendC::Div(val, val, denom, count);
    }
    __aicore__ inline void ComputeCoreHighPerf(AscendC::LocalTensor<compute_t>& val_x,
                                       AscendC::LocalTensor<compute_t>& val_x2,
                                       AscendC::LocalTensor<compute_t>& val_res,
                                       int32_t count)
    {
        // 1. 定义常数
        constexpr compute_t c_val = 0.000207697530f;
        constexpr compute_t b_val = -0.0102459298f;
        constexpr compute_t a_val = 0.229270815f;
        constexpr compute_t d_val = 0.5f;
        constexpr compute_t one   = 1.0f;
        constexpr compute_t zero  = 0.0f;

        // 2. 计算 x^2
        // x^2
        AscendC::Mul(val_x2, val_x, val_x, count);

        // 3. 计算最内层: cx^2
        // res = c * x^2
        AscendC::Muls(val_res, val_x2, c_val, count);

        // 4. 计算: b + cx^2
        // res = res + b
        AscendC::Adds(val_res, val_res, b_val, count);

        // 5. 计算: x^2(b + cx^2)
        // res = res * x^2
        AscendC::Mul(val_res, val_res, val_x2, count);

        // 6. 计算: a + x^2(b + cx^2)
        // res = res + a
        AscendC::Adds(val_res, val_res, a_val, count);

        // 7. 计算: x(a + x^2(b + cx^2))
        // res = res * x
        AscendC::Mul(val_res, val_res, val_x, count);

        // 8. 计算: x(...) + d -> L(x)
        // res = res + d
        AscendC::Adds(val_res, val_res, d_val, count);

        // 9. 截断: min(1, L(x))
        AscendC::Mins(val_res, val_res, one, count);

        // 10. 截断: max(0, ...) -> Sigmoid Result
        AscendC::Maxs(val_res, val_res, zero, count);
    }
    // -------------- 模板：往/返 cast + 调度 --------------
    template<typename SRC, typename DST>
    __aicore__ inline void ComputeTyped(int32_t progress)
    {
        AscendC::LocalTensor<SRC> xLocal = inQueueX.DeQue<SRC>();
        AscendC::LocalTensor<DST> yLocal = outQueueY.AllocTensor<DST>();

        const int32_t count = this->processDataNum;

        // 1. 申请 float 中间缓存
        AscendC::LocalTensor<compute_t> xF32 = tmp1.Get<compute_t>();
        AscendC::LocalTensor<compute_t> yF32 = tmp2.Get<compute_t>();

        // 2. 输入 -> float
        if constexpr (std::is_same_v<SRC, compute_t>) {
            AscendC::DataCopy(xF32, xLocal, count);          // float 无需 cast
        } else {
            AscendC::Cast(xF32, xLocal, AscendC::RoundMode::CAST_NONE, count);
        }

        // 3. 核心计算
        ComputeCore(xF32, yF32, count);

        // 4. float -> 输出
        if constexpr (std::is_same_v<DST, compute_t>) {
            AscendC::DataCopy(yLocal, yF32, count);          // float 无需 cast
        } else {
            AscendC::Cast(yLocal, yF32, AscendC::RoundMode::CAST_ROUND, count);
        }

        outQueueY.EnQue<DST>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    // -------------- 入口：自动根据 DTYPE_X / DTYPE_Y 分发 --------------
    __aicore__ inline void Compute(int32_t progress)
    {
        #if defined(HIGH_PERFORMANCE) && HIGH_PERFORMANCE == 1
        if constexpr (TILING_KEY_IS(1)) {
            ComputeCoreHighPerf();
            return;
        } 
        #endif
        if constexpr (std::is_same_v<DTYPE_X, bfloat16_t> && TILING_KEY_IS(2)){
            ComputeCoreTinyOrNano();
        } else {
            ComputeCore();
        }

        
        ComputeTyped<src_t, dst_t>(progress);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
		AscendC::LocalTensor<DTYPE_Y> yLocal = outQueueY.DeQue<DTYPE_Y>();  
		AscendC::DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
		outQueueY.FreeTensor(yLocal);
    }
private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1, tmp2;
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};




extern "C" __global__ __aicore__ void sigmoid(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
    KernelSigmoid op;
    op.Init(x, y, tiling_data.smallCoreDataNum, 
            tiling_data.bigCoreDataNum, tiling_data.finalBigTileNum, 
            tiling_data.finalSmallTileNum, tiling_data.tileDataNum, 
            tiling_data.smallTailDataNum, tiling_data.bigTailDataNum, 
            tiling_data.tailBlockNum);  
    op.Process();
}