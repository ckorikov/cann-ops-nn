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
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"
#include "array_ops.h"
#include "log/log.h"

namespace domi {

static Status ParseParamsGatherNd(const Message* op_src, ge::Operator& op_dest) {
  const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
  if (nullptr == node) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  int batch_dims = 0;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "batch_dims") {
      if (attr.i() != 0) {
        OP_LOGE(op_dest.GetName().c_str(), "only support batch_dims=0");
	return FAILED;
      }
      batch_dims = attr.i();
    }
  }
  op_dest.SetAttr("batch_dims", batch_dims);
  return SUCCESS;
}

REGISTER_CUSTOM_OP("GatherNd")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::GatherND"),
                   ge::AscendString("ai.onnx::9::GatherND"),
                   ge::AscendString("ai.onnx::10::GatherND"),
                   ge::AscendString("ai.onnx::11::GatherND"),
                   ge::AscendString("ai.onnx::12::GatherND"),
                   ge::AscendString("ai.onnx::13::GatherND"),
                   ge::AscendString("ai.onnx::14::GatherND"),
                   ge::AscendString("ai.onnx::15::GatherND"),
                   ge::AscendString("ai.onnx::16::GatherND"),
                   ge::AscendString("ai.onnx::17::GatherND"),
                   ge::AscendString("ai.onnx::18::GatherND")})
    .ParseParamsFn(ParseParamsGatherNd)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
