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
 * \file gru_plugin.cpp
 * \brief
 */
#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"
#include "array_ops.h"

namespace domi {

static Status  ParseParamsCommonGRU(const Message *op_src, ge::Operator &op_dest) {
    const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);

    if (nullptr == node) {
        ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
        return FAILED;
    }
    
    int hidden_size = 0;
    for (const auto& attr: node->attribute()) {
        if (attr.name() == "hidden_size" && attr.type() == ge::onnx::AttributeProto::INT) {
            hidden_size = attr.i();
        }
        if (attr.name() == "direction" && attr.type() == ge::onnx::AttributeProto::STRING) {
            op_dest.SetAttr("direction", attr.s());
        }
    }
    op_dest.SetAttr("hidden_size", hidden_size);

    return SUCCESS;
}

REGISTER_CUSTOM_OP("CommonGRU")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::GRU"),
                   ge::AscendString("ai.onnx::9::GRU"),
                   ge::AscendString("ai.onnx::10::GRU"),
                   ge::AscendString("ai.onnx::11::GRU"),
                   ge::AscendString("ai.onnx::12::GRU"),
                   ge::AscendString("ai.onnx::13::GRU"),
                   ge::AscendString("ai.onnx::14::GRU"),
                   ge::AscendString("ai.onnx::15::GRU"),
                   ge::AscendString("ai.onnx::16::GRU"),
                   ge::AscendString("ai.onnx::17::GRU"),
                   ge::AscendString("ai.onnx::18::GRU")})
    .ParseParamsFn(ParseParamsCommonGRU)
    .ImplyType(ImplyType::TVM);

}  // namespace domi