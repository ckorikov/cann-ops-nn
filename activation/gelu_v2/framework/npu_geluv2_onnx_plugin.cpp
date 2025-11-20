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
using NodeProto = ge::onnx::NodeProto;

Status ParseParamsNpuGeluV2(const ge::Operator& op_src, ge::Operator& op_dest) {
    AscendString attrsString;
    std::string approximateMode = "none";

    if (op_src.GetAttr("attribute", attrsString) == ge::GRAPH_SUCCESS) {
        json attrs = json::parse(attrsString.GetString());
        for (json& attr : attrs["attribute"]) {
            if (attr["name"] == "approximate") {
                approximateMode = attr["s"];
            }
        }
    }
  
    op_dest.SetAttr("approximate", approximateMode);
    return SUCCESS;
}


// register npu_gelu_v2 op info to GE
REGISTER_CUSTOM_OP("GeluV2")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("npu::1::NPUGeluV2")})
  .ParseParamsByOperatorFn(ParseParamsNpuGeluV2)
  .ImplyType(ImplyType::TVM);
} // domi