/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_tiling.cpp
 * \brief
 */
#include <sstream>
#include <cctype>
#include "scatter_nd_tiling_base.h"
#include "atvoss/broadcast/broadcast_tiling.h"

namespace optiling {
static constexpr size_t SC_IN_INDICES_IDX = 0;
static constexpr size_t SC_IN_X_IDX = 1;
static constexpr size_t SC_IN_SHAPE_IDX = 2;
static constexpr size_t SC_OUT_Y_IDX = 0;

static const int64_t OUT_SPECIAL_DIM_0 = 640000;
static const int64_t OUT_SPECIAL_DIM_1 = 1;
static const int64_t OUT_SPECIAL_DIM_2 = 80;
static const int64_t OUT_SPECIAL_DIM_3 = 300000;
static const int64_t OUT_SPECIAL_DIM_4 = 256;
static const int64_t OUT_SPECIAL_DIM_5 = 279424;

// 32b aligned, ub can store all updates, not atomic
static const int64_t TILING_MODE_8 = 8;
// 32b aligned, ub can't store all var and updates, not atomic
static const int64_t TILING_MODE_9 = 9;
// update_data_num is less than 1 block, ub can store all var and updates, not atomic
static const int64_t TILING_MODE_10 = 10;
// update_data_num is less than 1 block, ub can store all var, not atomic
static const int64_t TILING_MODE_11 = 11;
// update_data_num is less than 1 block, ub can store all updates, not atomic
static const int64_t TILING_MODE_12 = 12;
// update_data_num is less than 1 block, ub can't store all var and updates, not atomic
static const int64_t TILING_MODE_13 = 13;
// update_data_num is more than 1 block, not atomic, and less than updateubnum
static const int64_t TILING_MODE_14 = 14;
// update_data_num is more than 1 block, not atomic, and more than updateubnum
static const int64_t TILING_MODE_15 = 15;
// high perf branch, update_data_num is less than 1 block
static const int64_t TILING_MODE_16 = 16;
// high perf branch, update_data_num is 32b aligned
static const int64_t TILING_MODE_17 = 17;

struct CalParams {
  int64_t indices_back;

  int64_t core_num;
  int64_t ub_size;
  int64_t update_size;
  int64_t indices_size;
  int64_t support_atomic;
  int64_t need_cast;

  int64_t var_num;
  int64_t indices_num;
  int64_t updates_num;
  int64_t update_data_num;
  int64_t max_indice;
  int64_t updates_data_each_block;
};

static bool CheckScatterNdTensorShape(const gert::TilingContext* context, const CalcShapeInfo& calc_shape_info,
                                      const int64_t indices_last_dim) {
  const int64_t indices_dims = calc_shape_info.indices_shape.GetDimNum();
  const int64_t updates_dims = calc_shape_info.var_shape.GetDimNum();
  const int64_t output_dims = calc_shape_info.out_shape.GetDimNum();

  OP_CHECK_IF(indices_dims <= 1,
                  OP_LOGE(
                      context->GetNodeName(), "the ndim of indices is less than 1 or equal to 1, indices_dims = %ld.",
                      indices_dims),
                  return false);

  OP_CHECK_IF(
      output_dims - indices_last_dim != updates_dims - indices_dims + 1,
      OP_LOGE(context->GetNodeName(),
                                      "output's shape and updates'shape are not equal in some dimensions "
                                      "output_dims - indices_last_dim = %ld, updates_dims - indices_dims + 1 = %ld.",
                                      output_dims - indices_last_dim, updates_dims - indices_dims + 1),
      return false);

  for (int64_t i = 0; i < indices_dims - 1; i++) {
    OP_CHECK_IF(calc_shape_info.indices_shape.GetDim(i) != calc_shape_info.var_shape.GetDim(i),
                    OP_LOGE(
                        context->GetNodeName(),
                        "indices's shape and updates'shape are not equal in some dimensions, "
                        "calc_shape_info.indices_shape.GetDim(i) = %ld, calc_shape_info.var_shape.GetDim(i) = %ld.",
                        calc_shape_info.indices_shape.GetDim(i), calc_shape_info.var_shape.GetDim(i)),
                    return false);
  }

  for (int64_t i = 0; i < updates_dims - indices_dims + 1; i++) {
    OP_CHECK_IF(
        calc_shape_info.var_shape.GetDim(indices_dims - 1 + i) != calc_shape_info.out_shape[indices_last_dim + i],
        OP_LOGE(context->GetNodeName(),
                                        "output's shape and updates'shape are not equal in some dimensions, "
                                        "calc_shape_info.var_shape.GetDim(indices_dims - 1 + i) = %ld, "
                                        "calc_shape_info.out_shape[indices_last_dim + i] = %ld.",
                                        calc_shape_info.var_shape.GetDim(indices_dims - 1 + i),
                                        calc_shape_info.out_shape[indices_last_dim + i]),
        return false);
  }
  return true;
}

static ge::graphStatus TilingPrepare4ScatterNd(gert::TilingParseContext* context) {
  auto compile_info = context->GetCompiledInfo<ScatterNdCompileInfo>();
  OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);

  OP_LOGD(context->GetNodeName(), "AscendC TilingPrepare4ScatterNd GRAPH_SUCESS.");
  return ge::GRAPH_SUCCESS;
  
}

static ge::graphStatus Tiling4ScatterNd(gert::TilingContext* context) {
  OP_LOGD(context->GetNodeName(), "ScatterNdTiling running begin");
  auto compile_info = reinterpret_cast<const ScatterNdCompileInfo*>(context->GetCompileInfo());
  OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  CalcShapeInfo calc_shape_info;

  const gert::StorageShape* indices_storage_shape = context->GetInputShape(SC_IN_INDICES_IDX);
  OP_CHECK_NULL_WITH_CONTEXT(context, indices_storage_shape);
  calc_shape_info.indices_shape = Ops::Base::EnsureNotScalar(indices_storage_shape->GetStorageShape());

  const gert::StorageShape* x_storage_shape = context->GetInputShape(SC_IN_X_IDX);
  OP_CHECK_NULL_WITH_CONTEXT(context, x_storage_shape);
  calc_shape_info.var_shape = Ops::Base::EnsureNotScalar(x_storage_shape->GetStorageShape());

  const gert::StorageShape* y_storage_shape = context->GetOutputShape(SC_OUT_Y_IDX);
  OP_CHECK_NULL_WITH_CONTEXT(context, y_storage_shape);
  calc_shape_info.out_shape = Ops::Base::EnsureNotScalar(y_storage_shape->GetStorageShape());

  int64_t indices_last_dim = calc_shape_info.indices_shape.GetDim(calc_shape_info.indices_shape.GetDimNum() - 1);
  OP_CHECK_IF(!CheckScatterNdTensorShape(context, calc_shape_info, indices_last_dim),
                  OP_LOGE(context->GetNodeName(), "CheckScatterNdTensorShape is failed!"),
                  return false);

  OP_LOGD(context->GetNodeName(), "ScatterNdTiling is ascendc. runing Smit tiling.");
  return TilingScatterNd(context);
}

// register tiling interface of the Tiling4ScatterNd op.
IMPL_OP_OPTILING(ScatterNd).Tiling(Tiling4ScatterNd).TilingParse<ScatterNdCompileInfo>(TilingPrepare4ScatterNd);
}  // namespace optiling
