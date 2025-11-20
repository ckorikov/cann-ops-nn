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
 * \file global_max_pool_plugin.cpp
 * \brief
 */
#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"
#include "array_ops.h"
#include "reduce_ops.h"


namespace domi {
using NodeProto = ge::onnx::NodeProto;

static Status ParseParamsGlobalMaxPool(const Message* op_src, ge::Operator& op_dest) {
  const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
  if (nullptr == node) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }

  int input_size = node->input_size();
  int output_size = node->output_size();
  op_dest.DynamicInputRegister("x", input_size);
  op_dest.DynamicOutputRegister("y", output_size);

  op_dest.SetAttr("name", node->name());
  op_dest.SetAttr("original_type", ge::AscendString("ai.onnx::11::GlobalMaxPool"));

  return SUCCESS;
}

static Status ParseOpToGraphGlobalMaxPool(const ge::Operator& op, ge::Graph& graph){
  std::string ori_name;
  if (op.GetAttr("name", ori_name) != SUCCESS) {
    ONNX_PLUGIN_LOGE(GetOpName(op).c_str(), "get name from op failed.");
    return FAILED;
  }

  bool keep_dims = true;
  
  auto data0 = ge::op::Data(ori_name + "_data0").set_attr_index(0);

  std::vector<int> axes = {-1, 2};
  auto tensor_axes = Vec2Tensor(axes, {2}, ge::DT_INT32);
  auto const_axes = ge::op::Const(ori_name + "_Const_0").set_attr_value(tensor_axes);
  auto global_max_pool = ge::op::ReduceMax(ori_name + "_RedeceMax").set_input_x(data0)
                                                                   .set_input_axes(const_axes)
                                                                   .set_attr_keep_dims(keep_dims);

  std::vector<ge::Operator> inputs{data0};
  std::vector<std::pair<ge::Operator, std::vector<size_t>>> outputs;
  outputs.emplace_back(global_max_pool, std::vector<std::size_t>{0});
  graph.SetInputs(inputs).SetOutputs(outputs);
  return SUCCESS;
}


REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::9::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::10::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::11::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::12::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::13::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::14::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::15::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::16::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::17::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::18::GlobalMaxPool")})
    .ParseParamsFn(ParseParamsGlobalMaxPool)
    .ParseOpToGraphFn(ParseOpToGraphGlobalMaxPool)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
