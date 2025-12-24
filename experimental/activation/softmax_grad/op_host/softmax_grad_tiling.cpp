#include <algorithm>
#include <cstdint>
#include <vector>

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "tiling_base/tiling_util.h"

// ✅ 和 select_v2 一样：补这两个
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"

#include "../op_kernel/softmax_grad_tiling_data.h"
#include "../op_kernel/softmax_grad_tiling_key.h"

namespace optiling {
namespace {

// ... 你原来的 GetAxesAttr / ComputeNAndDFromShapeAndAxes / GetShapeInfo 保持不变 ...

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context, size_t usrSize = 0)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    size_t* currentWorkspace = context->GetWorkspaceSizes(1); // 只允许 1 块
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

} // anonymous

ge::graphStatus SoftmaxGradTilingFunc(gert::TilingContext *context)
{
    int64_t batchSize   = 0;
    int64_t lastDimSize = 0;
    auto ret = GetShapeInfo(context, batchSize, lastDimSize);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SoftmaxGradTilingFunc: GetShapeInfo failed.");
        return ret;
    }

    uint32_t blockDim = context->GetBlockDim();
    if (blockDim == 0U) blockDim = 1U;

    int64_t needCoreNum = std::min<int64_t>(batchSize, static_cast<int64_t>(blockDim));
    if (needCoreNum <= 0) needCoreNum = 1;

    // ✅ 建议固定 tileSize（和 kernel 端一致），减少规约复杂度/代码体积
    constexpr int64_t kTileSize = 1024; // 必须是 64 的倍数更舒服
    int64_t tileSize = (lastDimSize > kTileSize) ? kTileSize : lastDimSize;
    if (tileSize <= 0) tileSize = 1;

    auto *tilingData = context->GetTilingData<SoftmaxGradTilingData>();
    if (tilingData == nullptr) {
        OP_LOGE(context, "GetTilingData<SoftmaxGradTilingData>() returned nullptr.");
        return ge::GRAPH_FAILED;
    }

    // workspace：先按 0 + sys workspace（后续真做非连续再加 usrSize）
    OP_CHECK_IF(GetWorkspaceSize(context, 0) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    tilingData->batchSize   = batchSize;
    tilingData->lastDimSize = lastDimSize;
    tilingData->needCoreNum = needCoreNum;
    tilingData->tileSize    = tileSize;

    // ✅ 关键：设置 tilingKey（照 select_v2）
    // 注意：这里用你 softmax_grad_tiling_key.h 里定义的 SCH_MODE_0 宏名
    uint64_t tilingKey = GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    context->SetBlockDim(static_cast<uint32_t>(needCoreNum));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftmaxGrad).Tiling(SoftmaxGradTilingFunc);

} // namespace optiling
