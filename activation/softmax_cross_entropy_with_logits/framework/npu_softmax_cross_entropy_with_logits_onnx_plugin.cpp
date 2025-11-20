/* Copyright (C) 2023. Huawei Technologies Co., Ltd. All
rights reserved.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0.
 * You may not use this file except in compliance with the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http://www.apache.org/licenses/LICENSE-2.0
 */
#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;

static Status ParseParamsNpuSoftmaxCrossEntropyWithLogits(const Message* op_src, ge::Operator& op_dest) {
  const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  return SUCCESS;
}

// register op info to GE
REGISTER_CUSTOM_OP("SoftmaxCrossEntropyWithLogits")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::11::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::12::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::13::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::14::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::15::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::16::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::17::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::18::NPUSoftmaxCrossEntropyWithLogits")})
    .ParseParamsFn(ParseParamsNpuSoftmaxCrossEntropyWithLogits)
    .ImplyType(ImplyType::TVM);
}  // namespace domi