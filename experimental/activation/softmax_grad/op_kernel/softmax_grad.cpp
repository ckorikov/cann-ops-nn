#include "softmax_grad.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace SoftmaxGrad;

// ✅ 真实实现放到一个内部函数，减少重复（也减小体积）
static __aicore__ inline void SoftmaxGradLaunch(GM_ADDR softmax,
                                               GM_ADDR gradSoftmax,
                                               GM_ADDR gradX,
                                               GM_ADDR workspace,
                                               GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxGradTilingData, tilingData, tiling);

    using T = DTYPE_SELF; // 和 select_v2 一样：第一个输入的 dtype
    SoftmaxGradND<T> op;
    op.Init(softmax, gradSoftmax, gradX, workspace, &tilingData);
    op.Process();
}

// ① 模板版本：兼容 wrapper 生成 softmax_grad<TEMPLATE_PARAMS>(...)
template <uint32_t schMode>
__global__ __aicore__ void softmax_grad(GM_ADDR softmax,
                                       GM_ADDR gradSoftmax,
                                       GM_ADDR gradX,
                                       GM_ADDR workspace,
                                       GM_ADDR tiling)
{
    (void)schMode; // 当前不靠 schMode 做 dtype 分支（减少体积/避免编译炸）
    SoftmaxGradLaunch(softmax, gradSoftmax, gradX, workspace, tiling);
}

// ② 非模板版本：兼容 wrapper 生成 softmax_grad(...)
extern "C" __global__ __aicore__ void softmax_grad(GM_ADDR softmax,
                                                  GM_ADDR gradSoftmax,
                                                  GM_ADDR gradX,
                                                  GM_ADDR workspace,
                                                  GM_ADDR tiling)
{
    SoftmaxGradLaunch(softmax, gradSoftmax, gradX, workspace, tiling);
}
