/* Copyright (c) Huawei Technologies Co., Ltd. 2012-2020. All rights reserved.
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
using NodeProto = ge::onnx::NodeProto;
static Status ParseParamsCelu(const Message* op_src, ge::Operator& op_dest) {
  const NodeProto* node = reinterpret_cast<const NodeProto*>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }
  float alpha_value = 1.0;
  op_dest.SetAttr("alpha", alpha_value);
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "alpha" &&
        attr.type() == ge::onnx::AttributeProto::FLOAT) {
      alpha_value = attr.f();
      op_dest.SetAttr("alpha1", alpha_value);
      op_dest.SetAttr("alpha2", alpha_value);
    }
  }
  return SUCCESS;
}
// register Celu op info to GE
REGISTER_CUSTOM_OP("Celu")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("ai.onnx::8::Celu"),
                 ge::AscendString("ai.onnx::9::Celu"),
                 ge::AscendString("ai.onnx::10::Celu"),
                 ge::AscendString("ai.onnx::11::Celu"),
                 ge::AscendString("ai.onnx::12::Celu"),
                 ge::AscendString("ai.onnx::13::Celu"),
                 ge::AscendString("ai.onnx::14::Celu"),
                 ge::AscendString("ai.onnx::15::Celu"),
                 ge::AscendString("ai.onnx::16::Celu"),
                 ge::AscendString("ai.onnx::17::Celu"),
                 ge::AscendString("ai.onnx::18::Celu")})
  .ParseParamsFn(ParseParamsCelu)
  .ImplyType(ImplyType::TVM);
}  // namespace domi
