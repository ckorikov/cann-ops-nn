/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file npu_weight_quant_batchmatmul_v2_plugin.cc
 * \brief
 */
#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"
namespace domi
{

using NodeProto = ge::onnx::NodeProto;

static Status  ParseParamsWeightBatchQuantMatMulV2(const Message *opSrc, ge::Operator &opDst) {
  const NodeProto *node = reinterpret_cast<const NodeProto *>(opSrc);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(opDst.GetName().c_str(), "Dynamic cast opSrc to NodeProto failed.");
    return FAILED;
  }
  int antiquant_group_size = 0;
  int dtype = -1;
  for (auto attr : node->attribute()) {
    if (attr.name() == "antiquant_group_size" && attr.type() == ge::onnx::AttributeProto::INT) {
      antiquant_group_size = attr.i();
      continue;
    }
    if (attr.name() == "dtype" && attr.type() == ge::onnx::AttributeProto::INT) {
      dtype = attr.i();
      continue;
    }
  }
  // onnx doesn't have transpose attr
  opDst.SetAttr("transpose_x", false);
  opDst.SetAttr("transpose_weight", false);
  opDst.SetAttr("antiquant_group_size", antiquant_group_size);
  opDst.SetAttr("dtype", dtype);
  return SUCCESS;
}

REGISTER_CUSTOM_OP("WeightQuantBatchMatmulV2")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("npu::1::WeightQuantBatchMatmulV2"),
                 ge::AscendString("ai.onnx::11::NPUWeightQuantBatchMatmulV2"),
                 ge::AscendString("ai.onnx::12::NPUWeightQuantBatchMatmulV2"),
                 ge::AscendString("ai.onnx::13::NPUWeightQuantBatchMatmulV2"),
                 ge::AscendString("ai.onnx::14::NPUWeightQuantBatchMatmulV2"),
                 ge::AscendString("ai.onnx::15::NPUWeightQuantBatchMatmulV2"),
                 ge::AscendString("ai.onnx::16::NPUWeightQuantBatchMatmulV2"),
                 ge::AscendString("ai.onnx::17::NPUWeightQuantBatchMatmulV2"),
                 ge::AscendString("ai.onnx::18::NPUWeightQuantBatchMatmulV2"),
                 ge::AscendString("ai.onnx::19::NPUWeightQuantBatchMatmulV2")})
  .ParseParamsFn(ParseParamsWeightBatchQuantMatMulV2)
  .ImplyType(ImplyType::TVM);
}