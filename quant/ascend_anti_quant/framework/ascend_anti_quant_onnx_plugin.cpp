/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2019. All rights reserved.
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
#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"
#include "array_ops.h"

namespace domi {

static Status ParseParamsAscendAntiQuant(const Message* op_src, ge::Operator& op_dest) {
  const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  float scale = 0.0;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "scale" && attr.type() == ge::onnx::AttributeProto::FLOAT) {
      scale = attr.f();
      break;
    }
  }

  float offset = 0.0;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "offset" && attr.type() == ge::onnx::AttributeProto::FLOAT) {
      offset = attr.f()*(-1);
      break;
    }
  }

  op_dest.SetAttr("scale", scale);
  op_dest.SetAttr("offset", offset);

  int dtype = 0;  // DT_FLOAT
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "dtype" && attr.type() == ge::onnx::AttributeProto::INT) {
      dtype = attr.i();
      break;
    }
  }

  bool sqrt_mode = false;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "sqrt_mode" && attr.i() != 0) {
      sqrt_mode = true;
      break;
    }
  }

  op_dest.SetAttr("dtype", dtype);
  op_dest.SetAttr("sqrt_mode", sqrt_mode);

  return SUCCESS;
}

// register AscendAntiQuant op info to GE
REGISTER_CUSTOM_OP("AscendAntiQuant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::9::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::10::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::11::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::12::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::13::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::14::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::15::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::16::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::17::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::18::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::19::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::20::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::21::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::22::AscendAntiQuant")})
    .ParseParamsFn(ParseParamsAscendAntiQuant)
    .ImplyType(ImplyType::TVM);
}  // namespace domi