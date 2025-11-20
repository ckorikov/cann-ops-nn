/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020. All rights reserved.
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
 * \file softmax_cross_entropy_loss.cc
 * \brief
 */
#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"
#include "array_ops.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;
static Status ParseParamsSoftmaxCrossEntropyLoss(const Message *op_src, ge::Operator &op_dest) {
  const NodeProto *node = dynamic_cast<const NodeProto *>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  for (const auto &attr : node->attribute()) {
    if (attr.name() == "ignore_index" && attr.type() == ge::onnx::AttributeProto::INT) {
      int64_t ignore_index = attr.i();
      op_dest.SetAttr("ignore_index", ignore_index);
    } 
    if (attr.name() == "reduction" && attr.type() == ge::onnx::AttributeProto::STRING) {
      std::string reduction = attr.s();
      op_dest.SetAttr("reduction", reduction);
    }
  }

  return SUCCESS;
}
// register SoftmaxCrossEntropyLoss op info to GE
REGISTER_CUSTOM_OP("SoftmaxCrossEntropyLoss")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("ai.onnx::12::SoftmaxCrossEntropyLoss"),
                 ge::AscendString("ai.onnx::13::SoftmaxCrossEntropyLoss"),
                 ge::AscendString("ai.onnx::14::SoftmaxCrossEntropyLoss"),
                 ge::AscendString("ai.onnx::15::SoftmaxCrossEntropyLoss"),
                 ge::AscendString("ai.onnx::16::SoftmaxCrossEntropyLoss"),
                 ge::AscendString("ai.onnx::17::SoftmaxCrossEntropyLoss"),
                 ge::AscendString("ai.onnx::18::SoftmaxCrossEntropyLoss")})
  .ParseParamsFn(ParseParamsSoftmaxCrossEntropyLoss)
  .ImplyType(ImplyType::TVM);
}  // namespace domi