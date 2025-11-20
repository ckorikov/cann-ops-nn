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

#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"
#include "array_ops.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;


static Status ParseParamsAdaCast(const Message *op_src, ge::Operator &op_dst) {
  const NodeProto *node = reinterpret_cast<const NodeProto *>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dst).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }
  int pixel_value = 65535;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "pixel" && attr.type() == ge::onnx::AttributeProto::INT) {
      pixel_value = attr.i();
    }
  }
  op_dst.SetAttr("pixel", pixel_value);

  return SUCCESS;
}

REGISTER_CUSTOM_OP("AdaCast")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("ai.onnx::8::AdaCast"),
                 ge::AscendString("ai.onnx::9::AdaCast"),
                 ge::AscendString("ai.onnx::10::AdaCast"),
                 ge::AscendString("ai.onnx::11::AdaCast"),
                 ge::AscendString("ai.onnx::12::AdaCast"),
                 ge::AscendString("ai.onnx::13::AdaCast"),
                 ge::AscendString("ai.onnx::14::AdaCast"),
                 ge::AscendString("ai.onnx::15::AdaCast"),
                 ge::AscendString("ai.onnx::16::AdaCast"),
                 ge::AscendString("ai.onnx::17::AdaCast"),
                 ge::AscendString("ai.onnx::18::AdaCast")})
  .ParseParamsFn(ParseParamsAdaCast)
  .ImplyType(ImplyType::TVM);
}  // namespace domi