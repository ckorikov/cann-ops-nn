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

static Status ParseParamsAscendRequantS16(const Message* op_src, ge::Operator& op_dest) {
  const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  bool dual_output = false;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "dual_output" && attr.i() != 0) {
      dual_output = true;
      break;
    }
  }

  bool relu_flag = false;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "relu_flag" && attr.i() != 0) {
      relu_flag = true;
      break;
    }
  }

  op_dest.SetAttr("dual_output", dual_output);
  op_dest.SetAttr("relu_flag", relu_flag);

  return SUCCESS;
}

// register AscendRequantS16 op info to GE
REGISTER_CUSTOM_OP("AscendRequantS16")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::AscendRequantS16"),
                   ge::AscendString("ai.onnx::9::AscendRequantS16"),
                   ge::AscendString("ai.onnx::10::AscendRequantS16"),
                   ge::AscendString("ai.onnx::11::AscendRequantS16"),
                   ge::AscendString("ai.onnx::12::AscendRequantS16"),
                   ge::AscendString("ai.onnx::13::AscendRequantS16"),
                   ge::AscendString("ai.onnx::14::AscendRequantS16"),
                   ge::AscendString("ai.onnx::15::AscendRequantS16"),
                   ge::AscendString("ai.onnx::16::AscendRequantS16"),
                   ge::AscendString("ai.onnx::17::AscendRequantS16"),
                   ge::AscendString("ai.onnx::18::AscendRequantS16"),
                   ge::AscendString("ai.onnx::19::AscendRequantS16"),
                   ge::AscendString("ai.onnx::20::AscendRequantS16"),
                   ge::AscendString("ai.onnx::21::AscendRequantS16"),
                   ge::AscendString("ai.onnx::22::AscendRequantS16")})
    .ParseParamsFn(ParseParamsAscendRequantS16)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
