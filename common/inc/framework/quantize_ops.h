/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2019. All rights reserved.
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
 * \file quantize_ops.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_PROTO_INC_QUANTIZE_OPS_H_
#define OPS_BUILT_IN_OP_PROTO_INC_QUANTIZE_OPS_H_
#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Dequantizes the input tensor into a float tensor.
* [min_range, max_range] are float32 tensors that specify the range
* for "y".
* The "mode" attribute controls exactly which calculations are used to convert
* the float values to their quantized equivalents.
* @par Inputs:
* @li x: A Tensor. Must be one of the following types: qint8, quint8, qint32, quint16, qint16.
* Shape suport 1D ~ 8D. The format support ND or NC1HWC0.
* @li min_range: A Tensor of type float32.
* Specifies the minimum scalar value possibly produced for the input. Shape suport 1D ~ 8D.
* The format support ND or NC1HWC0. Has the same format as "x".
* @li max_range: A Tensor of type float32.
* Specifies the maximum scalar value possibly produced for the input. The format support ND or NC1HWC0.
* Shape suport 1D ~ 8D. "max_range" has the same shape as "min_range". Has the same format as "x". \n

* @par Attributes:
* mode: An optional string from: "MIN_COMBINED", "MIN_FIRST", and "SCALED".
* Defaults to "MIN_COMBINED" . \n

* @par Outputs:
* y: A dictionary of type float32. The format support ND or NC1HWC0.
* "y" has the same shape and format as "x". \n

* @attention Constraints:
* @li "min_range" and "max_range" have the same shapes.
* @li "x" and "y" have the same shapes. \n

* @par Third-party framework compatibility
* Compatible with the TensorFlow operator Dequantize.
*/
REG_OP(Dequantize)
    .INPUT(x, TensorType(DT_QINT8, DT_QUINT8, DT_QINT32, DT_QINT16, DT_QUINT16))
    .INPUT(min_range, TensorType{DT_FLOAT})
    .INPUT(max_range, TensorType{DT_FLOAT})
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(mode, String, "MIN_COMBINED")
    .OP_END_FACTORY_REG(Dequantize)

/**
* @brief Quantizes the input, scales/zero_points support broadcasting operations. \n
*
* @par Inputs:
* @li x: A required tensor of type float16, float32 or bfloat16, specifying the input.
* @li scales: A required tensor of type float32 or bfloat16, specifying the scaling ratio.
* @li zero_points: An optional tensor of type int8, uint8, int32, float32 or bfloat16, specifying the offset. \n
*
* @par Attributes:
* @li dtype: A required string from "torch.qint8, torch.quint8, torch.qint32, torch.hifloat8, torch.float8_e5m2, torch.float8_e4m3fn", specifying the quantified dtype.
* @li axis: An optional int, must be in the range [-rank(input x), rank(input x)), describes which dimension of the input tensor x to be processed. 
* When scales's dimension number and size is 1, axis makes no effect. Default is 1. \n
*
* @attention Constraints:
* @li When scales or zero_points's dtype is bfloat16, other inputs' dtype should also be bfloat16.
* @li Scales and zero_points's shape should be the same.
* @li Scales and zero_points's dimension number should be 1 or the same with x.
* @li When scales's dimension number is 1, it should be 1 or the same with the dimension specified by attributes[axis] of input x.
* @li When scales's dimension number is the same with x, the dimension specified by attributes[axis] shoule be 1 or the same with x's, others should be 1. \n 
*
* @par Outputs:
* y: A required tensor of type int8, uint8, int32, hifloat8, float8_e5m2 or float8_e4m3fn, shape should be the same with input x, 
* dtype should be consistent with attributes[dtype]. \n
*/
REG_OP(Quantize)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(scales, TensorType({DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(zero_points, TensorType({DT_INT8, DT_UINT8, DT_INT32, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_INT8, DT_UINT8, DT_INT32, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN}))
    .REQUIRED_ATTR(dtype, String)
    .ATTR(axis, Int, 1)
    .OP_END_FACTORY_REG(Quantize)

/**
* @brief Quantizes the input.

* @par Inputs:
* x: A tensor of type float16 or float32, specifying the input. 
* The format must be NC1HWC0, FRACTAL_NZ, NDC1HWC0 or ND. Shape supports 1D ~ 8D.
* If "dst_type" is 29, the last dimension of the shape must be divisible by 2. \n

* @par Attributes:
* @li scale: A required float32, specifying the scaling ratio.
* @li offset: A required float32, specifying the offset.
* @li sqrt_mode: An optional bool, specifying whether to perform square on "scale", either "True" or "False".
* Defaults to "False".
* @li round_mode: An optional string, specifying the cast mode.
* The value range is [Round, Floor, Ceil, Trunc, Hybrid]. Defaults to "Round".
* @li dst_type: An optional int32, specifying the output data type. 
* Defaults to "2", represents dtype "DT_INT8". "29" represents dtype "DT_INT4", "34" represents dtype "DT_HIFLOAT8", "35" represents dtype "DT_FLOAT8_E5M2", "36" represents dtype "DT_FLOAT8_E4M3FN". \n

* @par Outputs:
* y: The quantized output tensor of type int8, int4, hifloat8, float8_e5m2 or float8_e4m3fn. 
* The format must be NC1HWC0, FRACTAL_NZ, NDC1HWC0 or ND. Shape supports 1D ~ 8D.
* Has the same format and shape as input "x". \n

* @attention Constraints:
* @li round_mode value range is [Round, Floor, Ceil, Trunc, Hybrid]. \n
* Round: round to nearest, tie to even(c language rint). \n
* Floor: round to minus infinity(c language floor). \n
* Ceil: round to positive infinity(c language ceil). \n
* Trunc: round to zero(c language trunc). \n
* Hybrid: only valid when output dtype is hifloat8. \n
* The following constraints apply to products other than Ascend 910_95 AI Processor: \n
* @li When format is FRACTAL_NZ, shape supports 4D ~ 8D.
* @li When "x" is dynamic shape, shape [-2] is not supported.
* @li When "x" is dynamic shape, the data type of output "y" does not support int4.
* @li When the format of "x" is ND, the data type of output "y" does not support int4. \n

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe.
*/
REG_OP(AscendQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT32}))
    .OUTPUT(y, TensorType({DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN}))
    .REQUIRED_ATTR(scale, Float)
    .REQUIRED_ATTR(offset, Float)
    .ATTR(sqrt_mode, Bool, false)
    .ATTR(round_mode, String, "Round")
    .ATTR(dst_type, Int, DT_INT8)
    .OP_END_FACTORY_REG(AscendQuant)

/**
* @brief Quantizes the input, scale/offset support broadcasting operations. \n

* @par Inputs:
* @li x: A required Tensor. Must be one of the following types: float16,
* float32, bfloat16. The format support ND. Shape support 1D ~ 8D. Specifying the input.
* @li scale: A required Tensor. Must be one of the following types: float16,
* float32, bfloat16. The format support ND. Shape support 1D ~ 8D. Specifying the scaling ratio.
* @li offset: An optional Tensor. Must be one of the following types: float16,
* float32, bfloat16. The format support ND. Shape support 1D ~ 8D. Shape is same as "scale". Specifying the offset. \n

* @par Attributes:
* @li sqrt_mode: An optional bool, specifying whether to perform square
* on "scale", either "True" or "False". Defaults to "False".
* @li round_mode: An optional string, specifying the cast type.
* The value range is ["round", "floor", "ceil", "trunc", "hybrid"]. Defaults to "round".
* @li dst_type: An optional int32, specifying the output data type.
* The value range is [DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN]. Defaults to DT_INT8.
* @li axis: An optional int32, describes which dimension of the input tensor x to be processed. Default is -1.
* Suppose x's dim number is D, axis should be in [-D, D - 1].
* if D > 2, axis should be -1, -2, D-2 or D-1. \n

* @attention Constraints:
* @li When dst_type is DT_FLOAT8_E5M2 or DT_FLOAT8_E4M3FN, round_mode only supports "round".
* @li When dst_type is DT_HIFLOAT8, round_mode supports "round" and "hybrid".
* @li When dst_type is other value, round_mode supports "round", "floor", "ceil" and "trunc".
* @li If dst_type is DT_INT4, the last dimension of the shape must be divisible by 2.
* @li The dtype of x, scale and offset must be same.
* @li scale and offset's shape should be the same.
* @li scale and offset's dimension number should be 1 or the same with x.
* @li When scale's dimension number is 1, it should be 1 or the same with the dimension specified by attributes[axis] of input x.
* @li When scale's dimension number is the same with x, the dimension specified by attributes[axis] shoule be 1 or the same with x's, others should be 1. \n 

* @par Outputs:
* y: The quantized output tensor of type int8, int4, hifloat8, float8_e5m2 or float8_e4m3fn. The format support ND.
* Shape support 1D ~ 8D. Has the same shape as input "x". Dtype should be the same as the attribute dst_type. \n
*/
REG_OP(AscendQuantV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(scale, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(offset, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN}))
    .ATTR(sqrt_mode, Bool, false)
    .ATTR(round_mode, String, "round")
    .ATTR(dst_type, Int, DT_INT8)
    .ATTR(axis, Int, -1)
    .OP_END_FACTORY_REG(AscendQuantV2)

/**
* @brief Dequantizes the input.

* @par Inputs:
* @li x: A tensor of type int32, specifying the input. Shape support 1D ~ 8D.
* The format must be FRACTAL_NZ, NC1HWC0 or NDC1HWC0.
* @li deq_scale: A required Tensor. Must be one of the following types: float16,
* uint64. The format must be NC1HWC0 or NDC1HWC0. If deq_scale is 1D tensor,
* shape must be same as the last dimension of x. Otherwise the number of 
* dimensions should be equal to x, the last dimension of shape should be 
* the same as x, others must be 1. \n

* @par Attributes:
* @li sqrt_mode: An optional bool, specifying whether to perform square root
* on "scale", either "True" or "False". Defaults to "False".
* @li relu_flag: An optional bool, specifying whether to perform ReLU, 
* either "True" or "False". Defaults to "False".
* @li dtype: An optional int32, specifying the output data type. Defaults to "0"
* , represents dtype "DT_FLOAT". \n

* @par Outputs:
* y: The dequantized output tensor of type float16 or float32. The format must 
* be FRACTAL_NZ, NC1HWC0 or NDC1HWC0. The shape is same as x. \n

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe.
*/
REG_OP(AscendDequant)
    .INPUT(x, TensorType({DT_INT32}))
    .INPUT(deq_scale, TensorType({DT_FLOAT16, DT_UINT64}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(sqrt_mode, Bool, false)
    .ATTR(relu_flag, Bool, false)
    .ATTR(dtype, Int, DT_FLOAT)
    .OP_END_FACTORY_REG(AscendDequant)

/**
* @brief Anti quantizes the input . \n

* @par Inputs:
* x: A multi-dimensional tensor of type int8, specifying the input.
* The format support ND. Shape support 1D ~ 8D.

* @par Attributes:
* @li scale: A required float32, specifying the scaling ratio.
* @li offset: A required float32, specifying the offset.
* @li dtype: An optional int32, specifying the output data type.
* Defaults to "DT_FLOAT".
* @li sqrt_mode: An optional bool, specifying whether to perform square root on
* "scale", either "True" or "False". Defaults to "False". \n

* @par Outputs:
* y: The dequantized output tensor of type float16 or float32.
* The format support ND. Shape support 1D ~ 8D. The shape is same as x. \n

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe.
*/
REG_OP(AscendAntiQuant)
    .INPUT(x, TensorType({DT_INT8}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .REQUIRED_ATTR(scale, Float)
    .REQUIRED_ATTR(offset, Float)
    .ATTR(dtype, Int, DT_FLOAT)
    .ATTR(sqrt_mode, Bool, false)
    .OP_END_FACTORY_REG(AscendAntiQuant)

/**
* @brief Anti quantizes the input . 

* @par Inputs:
* @li x: A multi-dimensional tensor of type int8/int4, specifying the input.
  The maximum dimension should not exceed 8 dimensions. Format support ND. 
* @li scale: A 1-D tensor of type float32/bfloat16, specifying the scale.
  Shape is (n,), where n can be 1. If n is not 1, it must be the same as
  the size of last dimension of x. Format support ND. 
* @li offset: A optional 1-D tensor of type float32/bfloat16, specifying the offset.
  The shape and dtype of offset should be same to scale. Format support ND. 

* @par Attributes:
* @li dst_type: A optional int32, specifying the output data type. Defaults to "DT_FLOAT16".
* @li sqrt_mode: A optional bool, specifying whether to perform square root on "scale", either "True" or "False".
* Defaults to "False" . \n

* @par Outputs:
* y: The dequantized output tensor of type float16 or bfloat16. \n

*/
REG_OP(AscendAntiQuantV2)
    .INPUT(x, TensorType({DT_INT8, DT_INT4}))
    .INPUT(scale, TensorType({DT_FLOAT, DT_BFLOAT16}))
    .OPTIONAL_INPUT(offset, TensorType({DT_FLOAT, DT_BFLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_BFLOAT16}))
    .ATTR(dst_type, Int, DT_FLOAT16)
    .ATTR(sqrt_mode, Bool, false)
    .OP_END_FACTORY_REG(AscendAntiQuantV2)

/**
* @brief Dequantizes the input of int16 . \n

* @par Inputs:
* @li x0: A tensor of type int32, specifying the input.
* The format support NC1HWC0, FRACTAL_NZ. Shape support 4D ~ 8D.
* @li deq_scale: A tensor of type uint64, specifying the scaling ratio.
* The format support NC1HWC0. Shape support 5D, must be 1 in n, h, w.
* @li x1: A tensor of type int16, specifying the input.
* The format support NC1HWC0, ND. Shape support 1D or 5D.
* When the format of x1 is ND, the shape length of x1 must be 1. \n

* @par Attributes:
* relu_flag: An optional bool, specifying whether to perform ReLU,
* either "True" or "False". Defaults to "False" . \n

* @par Outputs:
* y: The dequantized output tensor of type int16.
* The format support NC1HWC0, FRACTAL_NZ. Shape support 4D ~ 8D.
* The shape and format are the same as input "x0". \n

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe.
*/
REG_OP(AscendDequantS16)
  .INPUT(x0, TensorType({DT_INT32}))
  .INPUT(deq_scale, TensorType({DT_UINT64}))
  .OPTIONAL_INPUT(x1, TensorType({DT_INT16}))
  .OUTPUT(y, TensorType({DT_INT16}))
  .ATTR(relu_flag, Bool, false)
  .OP_END_FACTORY_REG(AscendDequantS16)

/**
* @brief Requantizes the input.

* @par Inputs:
* @li x: A tensor of type int32, specifying the input. The format must be
* FRACTAL_NZ, NC1HWC0 or DNC1HWC0. Shape support 4D ~ 6D.
* @li req_scale:A required Tensor. The type only support uint64. The format
* must be NC1HWC0 or NDC1HWC0. If req_scale is 1D tensor, shape must be same as
* the last dimension of x. Otherwise the number of dimensions should be equal to
* x, the last dimension of shape should be same as x, others must be 1.
* Shape support 5D ~ 6D. Shape must be 1 in n,d,h,w. \n

* @par Attributes:
* relu_flag: An optional bool, specifying whether to perform ReLU,
* either "True" or "False". Defaults to "False" . \n

* @par Outputs:
* y: The dequantized output tensor of type int8. The format must be FRACTAL_NZ,
* NC1HWC0 or NDC1HWC0. The shape is same as x. \n

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe.
*/
REG_OP(AscendRequant)
  .INPUT(x, TensorType({DT_INT32}))
  .INPUT(req_scale, TensorType({DT_UINT64}))
  .OUTPUT(y, TensorType({DT_INT8}))
  .ATTR(relu_flag, Bool, false)
  .OP_END_FACTORY_REG(AscendRequant)

/**
* @brief Requantizes the input of int16 . \n

* @par Inputs:
* @li x0: A tensor of type int16, specifying the input. The format must be
* FRACTAL_NZ or NC1HWC0. Shape support 4D ~ 8D.
* @li req_scale: A tensor of type uint64, specifying the scaling ratio.
* The format support NC1HWC0. Shape support 5D, must be 1 in n, h, w.
* @li x1: A tensor of type int16, specifying the input.
* The format support NC1HWC0, FRACTAL_NZ. Shape support 4D ~ 8D.
* Has the same format as x. \n

* @par Attributes:
* @li dual_output: An optional bool, specifying whether to perform dual ouput,
* either "True" or "False". Defaults to "False".
* @li relu_flag: An optional bool, specifying whether to perform ReLU,
* either "True" or "False". Defaults to "False" . \n

* @par Outputs:
* @li y0: The dequantized output tensor of type int8.
* The format support FRACTAL_NZ and NC1HWC0. Shape support 4D ~ 8D.
* Has the same format and shape as input "x0".
* @li y1: The dequantized output tensor of type int16.
* The format support FRACTAL_NZ and NC1HWC0. Shape support 4D ~ 8D.
* Has the same format and shape as input "x0". \n

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe.
*/
REG_OP(AscendRequantS16)
  .INPUT(x0, TensorType({DT_INT16}))
  .INPUT(req_scale, TensorType({DT_UINT64}))
  .OPTIONAL_INPUT(x1, TensorType({DT_INT16}))
  .OUTPUT(y0, TensorType({DT_INT8}))
  .OUTPUT(y1, TensorType({DT_INT16}))
  .ATTR(dual_output, Bool, false)
  .ATTR(relu_flag, Bool, false)
  .OP_END_FACTORY_REG(AscendRequantS16)

/**
* @brief Quantizes the input of int8.

* @par Inputs:
* @li x: A tensor. Must be one of the following types: int8. The format support NZ.
* @li offset: A tensor. Must be one of the following types: int8. The format support NZ. \n

* @par Attributes:
* @li dst_type: Declare the output dtype. Support DT_INT8, DT_INT4. Defaults to DT_INT8. \n

* @par Outputs:
* @li y: A output Tensor. Must be one of the following types: int8, int4. The format support NZ. \n

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe, Onnx, Tensorflow or Pythorch.
*/
REG_OP(AscendWeightQuant)
  .INPUT(x, TensorType({DT_INT8}))
  .INPUT(offset, TensorType({DT_INT8}))
  .OUTPUT(y, TensorType({DT_INT8, DT_INT4}))
  .ATTR(dst_type, Int, DT_INT8)
  .OP_END_FACTORY_REG(AscendWeightQuant)

/**
* @brief Performs dynamic MX quantization on input tensor.
* Quantizes the input tensor along the specified axis using block-wise scaling factors.
* Supports various 4-bit and 8-bit floating point output formats.

* @par Inputs:
* @li x: An input tensor of type float16 or bfloat16.
* The shape supports at least 1 dimensions, and at most 7 dimensions.

* @par Attributes:
* @li axis: An optional int. Axis along which to quantize. Defaults to -1.
* must be in the range [-rank(input x), rank(input x)).
* @li round_mode: An optional string. Defaults to "rint".
* @li dst_type: An optional int. Declare the output y dtype. Support FLOAT4_E2M1, FLOAT4_E1M2,
* FLOAT8_E4M3FN or FLOAT8_E5M2. Defaults to FLOAT4_E2M1.
* @li blocksize: An optional int. Block size for quantization scaling factors.Defaults to 32.

* @par Outputs:
* @li y: Quantized output tensor. It has the same shape and rank as input x.
* @li mxscale: An output tensor of type FLOAT8_E8M0. Shape needs to meet the following conditions: \n
* - rank(mxscale) = rank(x) + 1.
* - axis_change = axis if axis >= 0 else axis + rank(x).
* - mxscale.shape[axis_change] = (ceil(x.shape[axis] / blocksize) + 2 - 1) / 2.
* - mxscale.shape[rank(x)] = 2.
* - Other dimensions match input x.
* mxscale tensor is padded with zeros to ensure its size along the quantized axis is even.

* @attention Constraints:
* @li When dst_type is DT_FLOAT8_E5M2 or DT_FLOAT8_E4M3FN, round_mode only supports "rint".
* @li When dst_type is DT_FLOAT4_E2M1 or DT_FLOAT4_E1M2, round_mode supports "rint", "floor" and "round".
* @li If dst_type is DT_FLOAT4_E2M1 or DT_FLOAT4_E1M2, the input x last dimension of the shape must be divisible by 2.
* @li The blocksize must be a multiple of 32 (non-zero) and ≤ 1024.

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe, ONNX, TensorFlow, or PyTorch.
*/
REG_OP(DynamicMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT6_E3M2, DT_FLOAT6_E2M3,
                           DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(mxscale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(axis, Int, -1)
    .ATTR(round_mode, String, "rint")
    .ATTR(dst_type, Int, DT_FLOAT4_E2M1)
    .ATTR(blocksize, Int, 32)
    .OP_END_FACTORY_REG(DynamicMxQuant)

/**
* @brief Quantizes the input to mxfp8 group-wisely, according to group_index. \n

* @par Inputs:
* @li x: A tensor of type float16 or bfloat16, specifying the input.
* The shape only supports 2 dimensions.
* @li group_index: A tensor of type int32, specifying the index of groups.
* The shape only supports 1 dimension.

* @par Attributes:
* @li round_mode: An optional string, specifying the quantization rounding mode. 
* Defaults and only supports "rint".
* @li dst_type: An optional int, specifying the dtype of output y.
* Defaults to FLOAT8_E5M2, only supports FLOAT8_E4M3FN or FLOAT8_E5M2.
* @li blocksize: An optional int, specifying the block size of quantization.
* Defaults and only supports 32.

* @par Outputs:
* @li y: An output tensor of type FLOAT8_E4M3FN or FLOAT8_E5M2. It has the same shape and rank as input x.
* @li mxscale: An output tensor of type FLOAT8_E8M0, the shape only supports 3 dimensions. \n
* - mxscale.shape[0] = x.shape[0] / (blocksize * 2) + group_index.shape[0].
* - mxscale.shape[1] = x.shape[1].
* - mxscale.shape[2] = 2.

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe, Onnx, Tensorflow or Pytorch.
*/
REG_OP(GroupedDynamicMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(group_index, TensorType({DT_Int32}))
    .OUTPUT(y, TensorType({DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(mxscale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(round_mode, String, "rint")
    .ATTR(dst_type, Int, DT_FLOAT8_E5M2)
    .ATTR(blocksize, Int, 32)
    .OP_END_FACTORY_REG(GroupedDynamicMxQuant)

/**
* @brief Online quantizes the input tensor per block.

* @par Inputs:
- x: A tensor of type float16 or bfloat16. Shape must be 2-dimensional.

* @par Attributes:
- min_scale: (Optional) Minimum scale value for quantization. Must be a positive float.
*   Defaults to 0.0.
- round_mode: (Optional) Quantization rounding mode. Valid values:
*   - "rint": Supported for FLOAT8_E5M2/FLOAT8_E4M3FN
*   - "round": Supported for HIFLOAT8 only
*   Defaults to "rint".
- dst_type: (Optional) Target data type enum value:
*   - 34: HIFLOAT8
*   - 35: FLOAT8_E5M2
*   - 36: FLOAT8_E4M3FN
*   Defaults to 35 (FLOAT8_E5M2).
- row_block_size: (Optional) Number of elements per block in row dimension.
*   Defaults to 1.
- col_block_size: (Optional) Number of elements per block in column dimension.
*   Defaults to 128.

* @par Outputs:
- y: Quantized tensor with same shape as input x. Data type depends on dst_type.
- scale: Scale tensor of type float. Shape is [ceil(x.rows/row_block_size), ceil(x.cols/col_block_size)].

* @par Third-party framework compatibility:
* Custom operator with no direct mapping in Caffe/ONNX/TensorFlow/PyTorch.
*/
REG_OP(DynamicBlockQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(y, TensorType({DT_HIFLOAT8, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(scale, TensorType({DT_FLOAT}))
    .ATTR(min_scale, Float, 0.0)
    .ATTR(round_mode, String, "rint")
    .ATTR(dst_type, Int, DT_FLOAT8_E5M2)
    .ATTR(row_block_size, Int, 1)
    .ATTR(col_block_size, Int, 128)
    .OP_END_FACTORY_REG(DynamicBlockQuant)
} // namespace ge

#endif  // OPS_BUILT_IN_OP_PROTO_INC_QUANTIZE_OPS_H_
