// /**
//  * This program is free software, you can redistribute it and/or modify.
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This file is a part of the CANN Open Software.
//  * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
//  * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
//  * the software repository for the full text of the License.
//  */

// /*!
//  * \file inplace_index_fill_tiling_simt.h
//  * \brief
//  */
// #ifndef INPLACE_INDEX_FILL_TILING_SIMT_H_
// #define INPLACE_INDEX_FILL_TILING_SIMT_H_

// #include "tiling_base/tiling_base.h"
// #include "register/tilingdata_base.h"

// namespace optiling {
// using namespace Ops::NN::Optiling;

// class IndexFillDTiling : public TilingBaseClass
// {
// public:
//     explicit InplaceIndexFillTiling(gert::TilingContext* context) : TilingBaseClass(context) {};

// private:
//     ge::graphStatus CheckDataType();
//     ge::graphStatus CheckShape();
// };

// class InplaceIndexFillSimtTiling : public TilingBaseClass
// {
// public:
//     explicit InplaceIndexFillSimtTiling(gert::TilingContext* context) : TilingBaseClass(context) {};

// protected:

// private:
// };

// }   // namespace optiling

// #endif  // INPLACE_INDEX_FILL_TILING_SIMT_H_