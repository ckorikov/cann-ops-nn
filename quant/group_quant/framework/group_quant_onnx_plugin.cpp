/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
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
#include "axis_util.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;
static const int32_t DTYPE_INT8 = 2;

static Status ParseParamsNpuGroupQuant(const Message* op_src, ge::Operator& op_dest) {
  const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  ge::DataType attrDstType = ge::DT_INT8;
  for (const auto& attr : node->attribute()) {
    if (attr.name() == "dst_type") {
      int32_t iDstType = attr.i();
      CHECK(iDstType != DTYPE_INT8,
            ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "attr dst_type only support 2(int8)"),
            return FAILED);
      attrDstType = static_cast<ge::DataType>(iDstType);
    }
  }
  op_dest.SetAttr("dst_type", attrDstType);

  return SUCCESS;
}

// register GroupQuant op info to GE
REGISTER_CUSTOM_OP("GroupQuant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::8::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::9::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::10::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::11::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::12::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::13::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::14::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::15::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::16::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::17::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::18::NPUGroupQuant")})
    .ParseParamsFn(ParseParamsNpuGroupQuant)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
