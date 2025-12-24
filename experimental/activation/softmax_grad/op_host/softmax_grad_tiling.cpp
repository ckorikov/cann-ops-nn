#include <algorithm>
#include <cstdint>

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"

#include "securec.h"

#include "../op_kernel/softmax_grad_tiling_data.h"
#include "../op_kernel/softmax_grad_tiling_key.h"

namespace optiling {
namespace {

// ---- 你原来的函数保持不变 ----
// GetAxesAttr / ComputeNAndDFromShapeAndAxes / GetShapeInfo ...
// ----------------------------

struct SoftmaxGradCompileInfo {};

static ge::graphStatus TilingParseForSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context, size_t usrSize)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + static_cast<size_t>(sysWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

// 简单对齐工具：向下对齐到 64（按你之前“64倍数更舒服”的建议）
static inline int64_t AlignDown(int64_t x, int64_t a)
{
    if (a <= 0) return x;
    return (x / a) * a;
}

} // anonymous

ge::graphStatus SoftmaxGradTilingFunc(gert::TilingContext* context)
{
    // 1) tiling data + 清零（对齐 select_v2）
    SoftmaxGradTilingData* tiling = context->GetTilingData<SoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(SoftmaxGradTilingData), 0, sizeof(SoftmaxGradTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"),
                return ge::GRAPH_FAILED);

    // 2) shape
    int64_t batchSize = 0;
    int64_t lastDimSize = 0;
    auto ret = GetShapeInfo(context, batchSize, lastDimSize);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetShapeInfo failed"), return ret);

    // 3) platform
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 4) core 分配（按 batch 切）
    int64_t needCoreNum = std::min<int64_t>(batchSize, coreNum);
    if (needCoreNum <= 0) needCoreNum = 1;

    // 5) tileSize 规划
    //    这里用固定上限 + 对齐，保持 kernel 端实现稳定；大 lastDim 由 mode1/mode2 去多轮处理
    constexpr int64_t kMaxTile = 1024;
    int64_t tileSize = std::min<int64_t>(lastDimSize, kMaxTile);
    tileSize = std::max<int64_t>(AlignDown(tileSize, 64), 64); // 至少 64，且 64 对齐
    if (tileSize > lastDimSize) tileSize = lastDimSize;
    if (tileSize <= 0) tileSize = 1;

    // 6) 选择 schMode：✅ 这里“确实用 1/2”
    //
    // 经验分段（可按你 kernel 的真实策略微调阈值）：
    // - mode0：lastDim 不大，1~2 个 tile 就能搞定（最省开销）
    // - mode1：中等 lastDim，多 tile 循环（更适合流水）
    // - mode2：超大 lastDim，走更激进调度（比如两阶段规约/更深流水/更多局部累加）
    //
    // 另外：如果 batch 很小（core 利用不起来），也倾向 mode1/0，减少调度开销
    uint32_t schMode = ELEMENTWISE_TPL_SCH_MODE_0;

    const int64_t tilesPerRow = (tileSize > 0) ? ((lastDimSize + tileSize - 1) / tileSize) : lastDimSize;
    if (tilesPerRow <= 2) {
        schMode = ELEMENTWISE_TPL_SCH_MODE_0;
    } else if (tilesPerRow <= 16) {
        schMode = ELEMENTWISE_TPL_SCH_MODE_1;
    } else {
        schMode = ELEMENTWISE_TPL_SCH_MODE_2;
    }

    // 小 batch 再做个“降档”，避免 mode2 过度设计（可选，但通常更稳）
    if (batchSize <= 2 && schMode == ELEMENTWISE_TPL_SCH_MODE_2) {
        schMode = ELEMENTWISE_TPL_SCH_MODE_1;
    }

    // 7) workspace（先 0 + sys）
    OP_CHECK_IF(GetWorkspaceSize(context, 0) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // 8) 填 tiling data
    tiling->batchSize   = batchSize;
    tiling->lastDimSize = lastDimSize;
    tiling->needCoreNum = needCoreNum;
    tiling->tileSize    = tileSize;

    // 9) 设置 tilingKey：✅ 按 schMode 选择 0/1/2
    const uint64_t tilingKey = SOFTMAX_GRAD_GET_TPL_TILING_KEY(schMode);
    context->SetTilingKey(tilingKey);

    // 10) blockDim
    context->SetBlockDim(static_cast<uint32_t>(needCoreNum));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftmaxGrad)
    .Tiling(SoftmaxGradTilingFunc)
    .TilingParse<SoftmaxGradCompileInfo>(TilingParseForSoftmaxGrad);

} // namespace optiling
