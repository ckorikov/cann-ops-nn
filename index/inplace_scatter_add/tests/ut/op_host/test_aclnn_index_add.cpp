/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_index_add.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;
using namespace std;

class l2_index_add_test : public testing::Test {
 protected:
  static void SetUpTestCase() { std::cout << "indexadd_test SetUp" << std::endl; }

  static void TearDownTestCase() { std::cout << "indexadd_test TearDown" << std::endl; }
};

TEST_F(l2_index_add_test, case_NULLPTR) {

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT((aclTensor*)nullptr, 0, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclScalar*)nullptr), OUTPUT((aclTensor*)nullptr));

  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_add_test, case_NULLPTR01) {

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT((aclTensor*)nullptr, 0, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclScalar*)nullptr), OUTPUT((aclTensor*)nullptr));

  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_add_test, case_NULLPTR02) {

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT((aclTensor*)nullptr, 0, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclScalar*)nullptr), OUTPUT((aclTensor*)nullptr));

  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_add_test, case_NULLPTR03) {

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT((aclTensor*)nullptr, 0, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclScalar*)nullptr), OUTPUT((aclTensor*)nullptr));

  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_add_test, case_NULLPTR04_workspace) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));

  // SAMPLE: only test GetWorkspaceSize
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(nullptr);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_add_test, case_FLOAT) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, Ascend910B_case_BF16) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_BF16, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_BF16, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, Ascend910B_case_BF16_one_element) {
  auto tensor_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0});
  auto source_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, Ascend910B_case_BF16_dim1) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_BF16, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 1;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 1});
  auto source_desc = TensorDesc({5, 3}, ACL_BF16, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_BF16_910_not_supported) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 1;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 1});
  auto source_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto out_desc = TensorDesc({5, 3}, ACL_BF16, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(out_desc));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}


TEST_F(l2_index_add_test, Ascend910B_case_FLOAT16) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 1;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({5, 3}, ACL_FLOAT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_self_dtype_INT64) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT64, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_source_dtype_INT64) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT64, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_source_error_dim) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3, 5}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_index_dtype_FLOAT) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_index_dtype_FLOAT_source_dtype_INT32) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_index_dtype_FLOAT_out_dtype_INT32) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto out_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NCHW).ValueRange(-10, 10);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(out_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_NCHW) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_NHWC) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}


TEST_F(l2_index_add_test, case_HWCN) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_HWCN).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_HWCN).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_HWCN).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_NDHWC) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NDHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NDHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NDHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_NCDHW) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCDHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCDHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_FLOAT16) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}


TEST_F(l2_index_add_test, case_INT32) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(static_cast<int32_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_INT16) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(static_cast<int16_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_INT8) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(static_cast<int8_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_index_add_test, case_UINT8) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_UINT8, ACL_FORMAT_NHWC).ValueRange(1, 5);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_UINT8, ACL_FORMAT_NHWC).ValueRange(1, 5);
  auto scalar_desc = ScalarDesc(static_cast<uint8_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));

  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_DOUBLE) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));

  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_INT64) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int64_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));

  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}


TEST_F(l2_index_add_test, case_self_LARGE_SHAPE) {
  auto tensor_desc = TensorDesc({7, 9, 11, 3, 4, 6, 9, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_source_LARGE_SHAPE) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 9, 11, 3, 4, 6, 9, 2, 2}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_self_source_LARGE_SHAPE) {
  auto tensor_desc = TensorDesc({7, 9, 11, 3, 4, 6, 9, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 9, 11, 3, 4, 6, 9, 2, 2}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckNotNull
TEST_F(l2_index_add_test, case_NOT_NULL) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(nullptr, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
  auto ut1 = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, nullptr, source_desc, scalar_desc), OUTPUT(tensor_desc));
  aclRet = ut1.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
  auto ut3 = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, nullptr), OUTPUT(tensor_desc));
  aclRet = ut3.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckDtypeValid
TEST_F(l2_index_add_test, case_DTYPE) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_UINT32, ACL_FORMAT_ND).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_UINT32, ACL_FORMAT_ND).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));

  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_shape_exception) {
  auto tensor_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 3;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(static_cast<int32_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_shape_exception01) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(static_cast<int32_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_out_nullptr) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(static_cast<int8_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc),
                      OUTPUT((aclTensor*)nullptr));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_add_test, case_LARGE_SHAPE01) {
  auto tensor_desc = TensorDesc({7, 9, 11, 3, 4, 6, 9, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 9, 11, 3, 4, 6, 9, 2, 2}, ACL_DOUBLE, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_shape_exception02) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 5}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(static_cast<int8_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc),
                      OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_shape_exception03) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(static_cast<int8_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc),
                      OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_index_int64) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT64, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT8, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(static_cast<int8_t>(1));
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc),
                      OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_self_shape_0_1_2_0) {
  auto tensor_desc = TensorDesc({0,1,2,0}, ACL_FLOAT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 2;
  auto index_desc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 1});
  auto source_desc = TensorDesc({0,1,2,0}, ACL_FLOAT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

TEST_F(l2_index_add_test, case_self_shape_0) {
  auto tensor_desc = TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_NHWC);
  int32_t dims = 0;
  auto index_desc = TensorDesc({}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0});
  auto source_desc = TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_NHWC);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

}

TEST_F(l2_index_add_test, case_self_shape_1) {
  auto tensor_desc = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_NHWC);
  int32_t dims = 0;
  auto index_desc = TensorDesc({8}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0});
  auto source_desc = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_NHWC);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_self_error_shape_0) {
  auto tensor_desc = TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_NHWC);
  int32_t dims = 2;
  auto index_desc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0});
  auto source_desc = TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_NHWC);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);

}

TEST_F(l2_index_add_test, case_INT64_01) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_INT64, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_INT64, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.2f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_BOOL) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_BOOL, ACL_FORMAT_NHWC);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_BOOL, ACL_FORMAT_NHWC);
  auto scalar_desc = ScalarDesc(1.2f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));


  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_DIM) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = -2;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_add_test, case_invalid_index) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  int32_t dims = 0;
  auto index_desc = TensorDesc({3, 1}, ACL_INT32, ACL_FORMAT_NHWC).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT16, ACL_FORMAT_NHWC).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);
  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_add_test, case_DIM_out_range) {
  auto tensor_desc = TensorDesc({5, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  int32_t dims = -5;
  auto index_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_NCHW).Value(vector<int32_t>{0, 2, 4});
  auto source_desc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
  auto scalar_desc = ScalarDesc(1.0f);

  auto ut = OP_API_UT(aclnnIndexAdd, INPUT(tensor_desc, dims, index_desc, source_desc, scalar_desc), OUTPUT(tensor_desc));
  // SAMPLE: only test GetWorkspaceSize
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}




