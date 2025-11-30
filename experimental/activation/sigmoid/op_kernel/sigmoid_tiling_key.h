#include "ascendc/host_api/tiling/template_argument.h"
#include "tiling/platform/platform_ascendc.h"
#define OTHERS_SOC 255

// 由于解析脚本通过正则表达式直接在代码文本中提取数字，因此传入的参数名不能出现数字
constexpr uint32_t argsA = (uint32_t)platform_ascendc::SocVersion::ASCEND310P;
constexpr uint32_t argsB = (uint32_t)platform_ascendc::SocVersion::ASCEND910;
constexpr uint32_t argsC = (uint32_t)platform_ascendc::SocVersion::ASCEND910B;
constexpr uint32_t argsD = (uint32_t)platform_ascendc::SocVersion::ASCEND910_93;

// 模板参数
ASCENDC_TPL_ARGS_DECL(Sigmoid, // 算子OpType
    ASCENDC_TPL_UINT_DECL(SOC_VERSION, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 
    argsA, 
    argsB, 
    argsC,
    argsD,
    OTHERS_SOC)
);

// 模板参数组合
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(SOC_VERSION, ASCENDC_TPL_UI_LIST, 
        argsA, 
        argsB, 
        argsC,
        argsD,
        OTHERS_SOC)
    ),
    
);