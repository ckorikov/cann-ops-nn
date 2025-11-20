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
 * \file npu_lstm_plugin.cc
 * \brief onnx plugin for custom operator npu_lstm
 */

#include "onnx_common.h"
#include "onnx/proto/ge_onnx.pb.h"
#include "log/log.h"
#include "array_ops.h"
#include "rnn.h"

namespace {
const int OUTPUT_SIZE = 8;
}
namespace domi {
using NodeProto = ge::onnx::NodeProto;

static Status ParseParamsNpuLSTM(const Message* op_src, ge::Operator& op_dest) {
  const NodeProto* node = dynamic_cast<const NodeProto*>(op_src);
  if (node == nullptr) {
    ONNX_PLUGIN_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
    return FAILED;
  }
  std::string direction = "UNIDIRECTIONAL";
  std::string gate_order = "ifjo";
  bool train = false;
  bool flag_seq = false;
  for (auto& attr : node->attribute()) {
    if (attr.name() == "direction" && attr.type() == ge::onnx::AttributeProto::INT && attr.i() == 1) {
      direction = "REDIRECTIONAL";
    } else if (attr.name() == "flagSeq" && attr.type() == ge::onnx::AttributeProto::INT && attr.i() == 1) {
      flag_seq = true;
    } else if (attr.name() == "train" && attr.type() == ge::onnx::AttributeProto::INT && attr.i() == 1) {
      train = true;
    }
  }
  op_dest.SetAttr("direction", direction);
  op_dest.SetAttr("gate_order", gate_order);
  op_dest.SetAttr("is_training", train);
  op_dest.SetAttr("flag_seq", flag_seq);
  op_dest.SetAttr("name", node->name());
  op_dest.SetAttr("original_type", ge::AscendString("npu::1::NPULstm"));

  auto input_size = node->input_size();
  op_dest.DynamicInputRegister("x", input_size);
  op_dest.DynamicOutputRegister("y", OUTPUT_SIZE);
  return SUCCESS;
}

static Status ParseOpToGraphNpuLSTM(const ge::Operator& op, ge::Graph& graph) {
  std::string ori_name, direction, gate_order;
  if (op.GetAttr("name", ori_name) != SUCCESS) {
    ONNX_PLUGIN_LOGE(GetOpName(op).c_str(), "get name from op failed.");
    return FAILED;
  }
  if (op.GetAttr("direction", direction) != SUCCESS) {
    ONNX_PLUGIN_LOGE(GetOpName(op).c_str(), "get direction from op failed.");
    return FAILED;
  }
  if (op.GetAttr("gate_order", gate_order) != SUCCESS) {
    ONNX_PLUGIN_LOGE(GetOpName(op).c_str(), "get gate_order from op failed.");
    return FAILED;
  }
  bool train, flag_seq;
  if (op.GetAttr("is_training", train) != SUCCESS) {
    ONNX_PLUGIN_LOGE(GetOpName(op).c_str(), "get is_training from op failed.");
    return FAILED;
  }
  if (op.GetAttr("flag_seq", flag_seq) != SUCCESS) {
    ONNX_PLUGIN_LOGE(GetOpName(op).c_str(), "get flag_seq from op failed.");
    return FAILED;
  }

  auto data_x = ge::op::Data(ori_name + "_x").set_attr_index(0);
  auto data_weight = ge::op::Data(ori_name + "_weight").set_attr_index(1);
  auto data_bias = ge::op::Data(ori_name + "_bias").set_attr_index(2);
  auto data_seq_length = ge::op::Data(ori_name + "_seq_length").set_attr_index(3);
  auto data_h = ge::op::Data(ori_name + "_h").set_attr_index(4);
  auto data_c = ge::op::Data(ori_name + "_c").set_attr_index(5);
  auto dynamic_rnn = ge::op::DynamicRNN(ori_name + "_DynamicRnn");
  if (flag_seq == true) {
    dynamic_rnn.set_input_x(data_x)
        .set_input_w(data_weight)
        .set_input_b(data_bias)
        .set_input_seq_length(data_seq_length)
        .set_input_init_h(data_h)
        .set_input_init_c(data_c)
        .set_attr_direction(direction)
        .set_attr_gate_order(gate_order)
        .set_attr_is_training(train);
  } else {
    auto identity = ge::op::Identity(ori_name + "_identity").set_input_x(data_seq_length);
    dynamic_rnn.set_input_x(data_x)
        .set_input_w(data_weight)
        .set_input_b(data_bias)
        .set_input_init_h(data_h)
        .set_input_init_c(data_c)
        .set_attr_direction(direction)
        .set_attr_gate_order(gate_order)
        .set_attr_is_training(train);
  }

  std::vector<ge::Operator> inputs{data_x, data_weight, data_bias, data_seq_length, data_h, data_c};
  std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexes;
  for (size_t i = 0; i < OUTPUT_SIZE; i++) {
    output_indexes.emplace_back(dynamic_rnn, std::vector<size_t>{i});
  }
  graph.SetInputs(inputs).SetOutputs(output_indexes);
  return SUCCESS;
}

// register npu_lstm op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPULstm"),
                   ge::AscendString("ai.onnx::11::NPULstm"),
                   ge::AscendString("ai.onnx::12::NPULstm"),
                   ge::AscendString("ai.onnx::13::NPULstm"),
                   ge::AscendString("ai.onnx::14::NPULstm"),
                   ge::AscendString("ai.onnx::15::NPULstm"),
                   ge::AscendString("ai.onnx::16::NPULstm"),
                   ge::AscendString("ai.onnx::17::NPULstm"),
                   ge::AscendString("ai.onnx::18::NPULstm")})
    .ParseParamsFn(ParseParamsNpuLSTM)
    .ParseOpToGraphFn(ParseOpToGraphNpuLSTM)
    .ImplyType(ImplyType::TVM);
}  // namespace domi