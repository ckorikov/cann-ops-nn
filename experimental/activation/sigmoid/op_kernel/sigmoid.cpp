#include "sigmoid.h"

template<uint32_t SOC_VERSION>
__global__ __aicore__ void sigmoid(GM_ADDR x, GM_ADDR y,
                                              GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SigmoidTilingData);
    GET_TILING_DATA_WITH_STRUCT(SigmoidTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KernelMetaType::KERNEL_TYPE_AIV_ONLY);
    KernelSigmoid<SOC_VERSION> op;
    op.Init(x, y,
            tilingData.smallCoreDataNum,
            tilingData.bigCoreDataNum,
            tilingData.finalBigTileNum,
            tilingData.finalSmallTileNum,
            tilingData.tileDataNum,
            tilingData.smallTailDataNum,
            tilingData.bigTailDataNum,
            tilingData.tailBlockNum);

    op.Process();
}