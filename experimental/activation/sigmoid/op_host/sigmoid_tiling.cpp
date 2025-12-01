#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"

#include "../op_kernel/sigmoid_tiling_key.h"
#include "../op_kernel/sigmoid_tiling_data.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

const uint32_t BUFFER_NUM = 2;
#define HIGH_PERFORMANCE 0
#define THRESHOLD_4K     4096
#define THRESHOLD_16K    16384
#define THRESHOLD_64K    65536
#define THRESHOLD_128K   131072
#define THRESHOLD_512K   524288
#define DATA_PER_CORE   1024
#define CORES_TIER1     4
#define CORES_TIER2     8
#define CORES_TIER3     16

struct SigmoidCompileInfo {};

static ge::graphStatus TilingParseForSigmoid([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
static int limitCoreNum(int maxCoreNum, int inputNum) {
    if (inputNum < THRESHOLD_4K) {
        // 每1024个数据使用1个核心，至少使用1核
        int cores = (inputNum + DATA_PER_CORE - 1) / DATA_PER_CORE;
        return cores > 0 ? cores : 1;
    } else if (inputNum < THRESHOLD_16K) {
        return CORES_TIER1;
    } else if (inputNum < THRESHOLD_64K) {
        return CORES_TIER2;
    } else if (inputNum < THRESHOLD_512K) {
        return CORES_TIER3;
    } else {
        return maxCoreNum;
    }
}
static ge::graphStatus SigmoidTilingFunc(gert::TilingContext* context)
{
    SigmoidTilingData* tiling = context -> GetTilingData<SigmoidTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(SigmoidTilingData), 0, sizeof(SigmoidTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    uint64_t ubSize;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto coreNum = ascendcPlatform.GetCoreNum();

    int64_t blockSize = 32;
    auto socVersion = ascendcPlatform.GetSocVersion();
    auto dataType = context->GetInputDesc(0)->GetDataType();
    
    // Based on the input length and the number of inputs, the number of bytes of the input data type is obtained
    uint32_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    uint32_t inputLength = inputNum * typeLength;
    uint32_t inputBytes = inputLength / inputNum;
    
    coreNum = limitCoreNum(coreNum, inputNum);

    uint32_t ubDataNumber = 0;

    bool isHighPerf = false;
    #if defined(HIGH_PERFORMANCE) && HIGH_PERFORMANCE == 1
        isHighPerf = true;
    #endif

    // 判断是否为 BF16 (根据实际工程枚举值修改)
    bool isBf16 = (dataType == ge::DT_BF16); 
    bool isFp16 = (dataType == ge::DT_FLOAT16);
    bool isFp32 = (dataType == ge::DT_FLOAT);

    if (isHighPerf && socVersion == platform_ascendc::SocVersion::ASCEND310P) {
        // --- 310P 高性能模式 (Poly) ---
        if (isBf16) {
            // In(2) + Out(2) + Poly1(2*2B) + Poly2(2*2B) + Cast(2*2B) = 4 + 2 + 2 + 2 = 10
            ubDataNumber = 10;
        } else {
            // FP16/FP32: In(2) + Out(2) + Poly1(1) + Poly2(1) = 6
            ubDataNumber = 6;
        }
    } else {
        // --- 常规计算模式 ---
        
        // 判断是否需要 Cast 到 Float (BF16 必须，FP16 在特定情况需要)
        bool needCastToFloat = isBf16;
        if (!isHighPerf && isFp16 && 
        (socVersion == platform_ascendc::SocVersion::ASCEND310P || 
        socVersion == platform_ascendc::SocVersion::ASCEND910 || 
        socVersion == platform_ascendc::SocVersion::ASCEND910B || 
        socVersion == platform_ascendc::SocVersion::ASCEND910_93)) {
            needCastToFloat = true;
        }

        if (needCastToFloat) {
            // In(2) + Out(2) + CastBuffer(2*float/dtype) + OnesBuffer(2*float/dtype)
            // 对于 BF16/FP16，float 是 2 倍大小，所以是 2+2+2+2 = 8
            ubDataNumber = 8; 
        } else {
            // Native FP32 or Native FP16
            // In(2) + Out(2) + Ones(1) = 5
            ubDataNumber = 5;
        }
    }

    uint8_t socVersionTiling = OTHERS_SOC;
    if (socVersion == platform_ascendc::SocVersion::ASCEND310P ||
        socVersion == platform_ascendc::SocVersion::ASCEND910 ||
        socVersion == platform_ascendc::SocVersion::ASCEND910B ||
        socVersion == platform_ascendc::SocVersion::ASCEND910_93) {
        socVersionTiling = (uint32_t)socVersion;
    } 
    const uint64_t tilingKey = GET_TPL_TILING_KEY(socVersionTiling);


    context->SetTilingKey(0);


    // The number of 32B data blocks that can be used for each data. DOUBLE BUFFER is already counted here
    uint32_t tileBlockNum = (ubSize / blockSize) / ubDataNumber;
    uint32_t tileDataNum = (tileBlockNum * blockSize) / inputBytes;

    // Input data for 32B alignment
    uint32_t inputLengthAlgin32 = (((inputLength + blockSize - 1) / blockSize) * blockSize);
    // There is at least 32B of data on each core, satisfying several settings for several cores. The maximum number of audits is the actual number of audits
    coreNum = (coreNum <  inputLengthAlgin32 / blockSize) ? coreNum : inputLengthAlgin32 / blockSize;
    coreNum = (coreNum >= 1) ? coreNum : 1;
    uint32_t everyCoreInputBlockNum = inputLengthAlgin32 / blockSize / coreNum;
    uint32_t tailBlockNum = (inputLengthAlgin32 / blockSize) % coreNum;
    
    // Small chunks are calculated and sliced several times using the number of data on each core
    uint32_t smallCoreDataNum = everyCoreInputBlockNum * blockSize / inputBytes;
    uint32_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint32_t finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    // Tail block calculation for small chunks of data
    uint32_t smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;
    
    // The total length of a large block of data is 32B larger than that of a small block of data
    everyCoreInputBlockNum += 1;
    uint32_t bigCoreDataNum = everyCoreInputBlockNum * blockSize / inputBytes;
    uint32_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint32_t finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    uint32_t bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;
    
    tiling->smallCoreDataNum = static_cast<uint32_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<uint32_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<uint32_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<uint32_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<uint32_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<uint32_t>(finalSmallTileNum);
    tiling->finalBigTileNum = static_cast<uint32_t>(finalBigTileNum);
    tiling->tailBlockNum = static_cast<uint32_t>(tailBlockNum);

    
    context->SetBlockDim(coreNum);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;

}
// tiling注册入口.
IMPL_OP_OPTILING(Sigmoid).Tiling(SigmoidTilingFunc).TilingParse<SigmoidCompileInfo>(TilingParseForSigmoid);
}
