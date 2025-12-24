\
/**
 * softmax_grad tiling key declare (aligned with add_example_tiling_key.h style)
 */
#ifndef SOFTMAX_GRAD_TILING_KEY_H
#define SOFTMAX_GRAD_TILING_KEY_H

#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

// 2-bit schMode: 0/1/2
#define SOFTMAX_GRAD_TPL_SCH_MODE_0 0
#define SOFTMAX_GRAD_TPL_SCH_MODE_1 1
#define SOFTMAX_GRAD_TPL_SCH_MODE_2 2

#define ELEMENTWISE_TPL_SCH_MODE_0 0
#define ELEMENTWISE_TPL_SCH_MODE_1 1
#define ELEMENTWISE_TPL_SCH_MODE_2 2

ASCENDC_TPL_ARGS_DECL(
  SoftmaxGrad,
  ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
                        ELEMENTWISE_TPL_SCH_MODE_0,
                        ELEMENTWISE_TPL_SCH_MODE_1,
                        ELEMENTWISE_TPL_SCH_MODE_2)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,ELEMENTWISE_TPL_SCH_MODE_0,ELEMENTWISE_TPL_SCH_MODE_1,
                         ELEMENTWISE_TPL_SCH_MODE_2)
    ),
);

#endif // SOFTMAX_GRAD_TILING_KEY_H
