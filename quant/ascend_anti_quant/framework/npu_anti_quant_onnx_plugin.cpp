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
using json = nlohmann::json;

namespace domi {

static Status  ParseParamsAntiQuant(const ge::Operator& op_src, ge::Operator& op_dest) {
    AscendString attrs_string;
    int dst_dtype = ge::DT_FLOAT16;
    constexpr bool sqrt_mode = false;

    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
      json attrs = json::parse(attrs_string.GetString());
      for (json& attr : attrs["attribute"]) {
          if (attr["name"] == "dst_dtype") {
              dst_dtype = attr["i"];
          }
      }
    }

    op_dest.SetAttr("dst_type", dst_dtype);
    op_dest.SetAttr("sqrt_mode", sqrt_mode);

    ge::TensorDesc tensor_desc = op_dest.GetOutputDesc(0);
    tensor_desc.SetDataType(static_cast<ge::DataType>(dst_dtype));
    auto ret_y = op_dest.UpdateOutputDesc("y", tensor_desc);
    if (ret_y != ge::GRAPH_SUCCESS) {
      ONNX_PLUGIN_LOGE(tensor_desc.GetName().c_str(), "change output format failed.");
      return FAILED;
    }

    return SUCCESS;
}

// register npu_anti_quant op info to GE
REGISTER_CUSTOM_OP("AscendAntiQuantV2")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("npu::1::NPUAntiQuant"),
                 ge::AscendString("ai.onnx::11::NPUAntiQuant"),
                 ge::AscendString("ai.onnx::12::NPUAntiQuant"),
                 ge::AscendString("ai.onnx::13::NPUAntiQuant"),
                 ge::AscendString("ai.onnx::14::NPUAntiQuant"),
                 ge::AscendString("ai.onnx::15::NPUAntiQuant"),
                 ge::AscendString("ai.onnx::16::NPUAntiQuant"),
                 ge::AscendString("ai.onnx::17::NPUAntiQuant"),
                 ge::AscendString("ai.onnx::18::NPUAntiQuant"),
                })
  .ParseParamsByOperatorFn(ParseParamsAntiQuant)
  .ImplyType(ImplyType::TVM);
} // namespace domi
