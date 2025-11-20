/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
 * \file npu_ge_glu_v2_plugin.cc
 * \brief
 */
#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;

static Status  ParseParamsNpuGeglu(const Message *op_src, ge::Operator &op_dest) {
  const NodeProto *node = dynamic_cast<const NodeProto *>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  op_dest.SetAttr("dim", -1);
  op_dest.SetAttr("approximate", 1);
  return SUCCESS;
}

// register npu_ge_glu_v2 op info to GE
REGISTER_CUSTOM_OP("GeGluV2")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("npu::1::NPUGeglu"),
                 ge::AscendString("ai.onnx::11::NPUGeglu"),
                 ge::AscendString("ai.onnx::12::NPUGeglu"),
                 ge::AscendString("ai.onnx::13::NPUGeglu"),
                 ge::AscendString("ai.onnx::14::NPUGeglu"),
                 ge::AscendString("ai.onnx::15::NPUGeglu"),
                 ge::AscendString("ai.onnx::16::NPUGeglu"),
                 ge::AscendString("ai.onnx::17::NPUGeglu"),
                 ge::AscendString("ai.onnx::18::NPUGeglu")})
  .ParseParamsFn(ParseParamsNpuGeglu)
  .ImplyType(ImplyType::TVM);
} // namespace domi
