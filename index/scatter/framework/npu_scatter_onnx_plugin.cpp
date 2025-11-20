/* Copyright (C) Huawei Technologies Co., Ltd 2023. All rights reserved.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0.You may not use this
 * file except in compliance with the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http:// www.apache.org/licenses/LICENSE-2.0
 */

#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;

// Required attr judge
static const int REQ_ATTR_NUM = 1;

static Status  ParseParamsNPUScatter(const Message* op_src, ge::Operator& op_dest) {
  const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  // The initialization of required attribute count
  int req_attr_count = 0;

  for (const auto& attr : node->attribute()) {
    if (attr.name() == "dim" && attr.type() == ge::onnx::AttributeProto::INT) {
      int dim = attr.i();
      op_dest.SetAttr("dimension", dim);
      ++req_attr_count;
    }
  }

  // Node must have required attribute dim
  if (req_attr_count != REQ_ATTR_NUM) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Node must have attr dim.");
    return FAILED;
  }

  return SUCCESS;
}

// register Scatter op info to GE
REGISTER_CUSTOM_OP("ArgMaxGrad")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUScatter"), 
                   ge::AscendString("ai.onnx::11::NPUScatter"), 
                   ge::AscendString("ai.onnx::12::NPUScatter"),
                   ge::AscendString("ai.onnx::13::NPUScatter"), 
                   ge::AscendString("ai.onnx::14::NPUScatter"), 
                   ge::AscendString("ai.onnx::15::NPUScatter"),
                   ge::AscendString("ai.onnx::16::NPUScatter"), 
                   ge::AscendString("ai.onnx::17::NPUScatter"),
                   ge::AscendString("ai.onnx::18::NPUScatter")})
    .ParseParamsFn(ParseParamsNPUScatter)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
