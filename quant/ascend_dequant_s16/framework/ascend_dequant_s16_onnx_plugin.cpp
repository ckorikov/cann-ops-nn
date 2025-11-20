/* Copyright (C) 2019. Huawei Technologies Co., Ltd. All rights reserved.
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
#include "array_ops.h"

namespace domi {

static Status ParseParamsAscendDequantS16(const Message* op_src, ge::Operator& op_dest) {
  const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  bool relu_flag = false;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "relu_flag" && attr.i() != 0) {
      relu_flag = true;
      break;
    }
  }

  op_dest.SetAttr("relu_flag", relu_flag);

  return SUCCESS;
}

// register AscendDequantS16 op info to GE
REGISTER_CUSTOM_OP("AscendDequantS16")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::AscendDequantS16"),
                   ge::AscendString("ai.onnx::9::AscendDequantS16"),
                   ge::AscendString("ai.onnx::10::AscendDequantS16"),
                   ge::AscendString("ai.onnx::11::AscendDequantS16"),
                   ge::AscendString("ai.onnx::12::AscendDequantS16"),
                   ge::AscendString("ai.onnx::13::AscendDequantS16"),
                   ge::AscendString("ai.onnx::14::AscendDequantS16"),
                   ge::AscendString("ai.onnx::15::AscendDequantS16"),
                   ge::AscendString("ai.onnx::16::AscendDequantS16"),
                   ge::AscendString("ai.onnx::17::AscendDequantS16"),
                   ge::AscendString("ai.onnx::18::AscendDequantS16"),
                   ge::AscendString("ai.onnx::19::AscendDequantS16"),
                   ge::AscendString("ai.onnx::20::AscendDequantS16"),
                   ge::AscendString("ai.onnx::21::AscendDequantS16"),
                   ge::AscendString("ai.onnx::22::AscendDequantS16")})
    .ParseParamsFn(ParseParamsAscendDequantS16)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
