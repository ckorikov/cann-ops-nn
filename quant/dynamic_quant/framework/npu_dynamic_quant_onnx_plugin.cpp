/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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
#include "nlohmann/json.hpp"

using namespace ge;

namespace domi {
using NodeProto = ge::onnx::NodeProto;

static Status  ParseParamsNpuDynamicQuant(const Message* op_src, ge::Operator& op_dest) {
    const NodeProto *node = dynamic_cast<const NodeProto *>(op_src);
    if (node == nullptr) {
      ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
      return FAILED;
    }
    return SUCCESS;
}

// register npu_dynamic_quant op info to GE
REGISTER_CUSTOM_OP("DynamicQuant")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("npu::1::NPUDynamicQuant"),
                 ge::AscendString("ai.onnx::11::NPUDynamicQuant"),
                 ge::AscendString("ai.onnx::12::NPUDynamicQuant"),
                 ge::AscendString("ai.onnx::13::NPUDynamicQuant"),
                 ge::AscendString("ai.onnx::14::NPUDynamicQuant"),
                 ge::AscendString("ai.onnx::15::NPUDynamicQuant"),
                 ge::AscendString("ai.onnx::16::NPUDynamicQuant"),
                 ge::AscendString("ai.onnx::17::NPUDynamicQuant"),
                 ge::AscendString("ai.onnx::18::NPUDynamicQuant"),
                })
  .ParseParamsFn(ParseParamsNpuDynamicQuant)
  .ImplyType(ImplyType::TVM);

// register npu_dynamic_quant op info to GE
REGISTER_CUSTOM_OP("DynamicQuantV2")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("npu::1::NPUDynamicQuantV2"),
                 ge::AscendString("ai.onnx::11::NPUDynamicQuantV2"),
                 ge::AscendString("ai.onnx::12::NPUDynamicQuantV2"),
                 ge::AscendString("ai.onnx::13::NPUDynamicQuantV2"),
                 ge::AscendString("ai.onnx::14::NPUDynamicQuantV2"),
                 ge::AscendString("ai.onnx::15::NPUDynamicQuantV2"),
                 ge::AscendString("ai.onnx::16::NPUDynamicQuantV2"),
                 ge::AscendString("ai.onnx::17::NPUDynamicQuantV2"),
                 ge::AscendString("ai.onnx::18::NPUDynamicQuantV2"),
                })
  .ParseParamsFn(ParseParamsNpuDynamicQuant)
  .ImplyType(ImplyType::TVM);
} // namespace domi
