/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
 * \file gather_plugin.cpp
 * \brief
 */
#include "onnx_common.h"
#include "array_ops.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"

namespace domi {

static Status ParseParamsGatherElements(const Message* op_src, ge::Operator& op_dest) {
  const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
  if (nullptr == node) {
    ge::AscendString op_name;
    (void)op_dest.GetName(op_name);
    ONNX_PLUGIN_LOGE(op_name.GetString(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  int dim_value = 0;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "axis" && attr.type() == ge::onnx::AttributeProto::INT) {
      dim_value = attr.i();
    }
  }
  op_dest.SetAttr("dim", dim_value);
  return SUCCESS;
}

REGISTER_CUSTOM_OP("GatherElements")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::GatherElements"),
                   ge::AscendString("ai.onnx::9::GatherElements"),
                   ge::AscendString("ai.onnx::10::GatherElements"),
                   ge::AscendString("ai.onnx::11::GatherElements"),
                   ge::AscendString("ai.onnx::12::GatherElements"),
                   ge::AscendString("ai.onnx::13::GatherElements"),
                   ge::AscendString("ai.onnx::14::GatherElements"),
                   ge::AscendString("ai.onnx::15::GatherElements"),
                   ge::AscendString("ai.onnx::16::GatherElements"),
                   ge::AscendString("ai.onnx::17::GatherElements"),
                   ge::AscendString("ai.onnx::18::GatherElements")})
    .ParseParamsFn(ParseParamsGatherElements)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
