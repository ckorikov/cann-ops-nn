/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permission and
 * limitations under the License.
 */
#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"
#include "array_ops.h"
 
namespace domi {
static Status parse_params_hard_max(const Message *op_src, ge::Operator &op_dest)
{
    const ge::onnx::NodeProto *node = reinterpret_cast<const ge::onnx::NodeProto *>(op_src);
    if (node == nullptr) {
        ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
        return FAILED;
    }
    int axis = -1;
    for (auto attr : node->attribute()) {
        if (attr.name() == "axis") {
            axis = attr.i();
        }
    }
    op_dest.SetAttr("axis", axis);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("HardMax")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Hardmax"),
                   ge::AscendString("ai.onnx::9::Hardmax"),
                   ge::AscendString("ai.onnx::10::Hardmax"),
                   ge::AscendString("ai.onnx::11::Hardmax"),
                   ge::AscendString("ai.onnx::12::Hardmax"),
                   ge::AscendString("ai.onnx::13::Hardmax"),
                   ge::AscendString("ai.onnx::14::Hardmax"),
                   ge::AscendString("ai.onnx::15::Hardmax"),
                   ge::AscendString("ai.onnx::16::Hardmax"),
                   ge::AscendString("ai.onnx::17::Hardmax"),
                   ge::AscendString("ai.onnx::18::Hardmax")})
    .ParseParamsFn(parse_params_hard_max)
    .ImplyType(ImplyType::TVM);
}
