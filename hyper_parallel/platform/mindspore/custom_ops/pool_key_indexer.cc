/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#include <optional>
#include <string>
#include <vector>
#include "ms_extension/all.h"
#include "module.h"

namespace custom {
ms::Tensor npu_pool_key_indexer(const ms::Tensor &query, const ms::Tensor &key, const ms::Tensor &weights,
    int64_t tail_count, int64_t topk, int64_t pool_size) {
    const auto &shape = query.shape();
    auto indices = ms::Tensor(ms::TypeId::kNumberTypeInt32,
        std::vector<int64_t>{shape[0], shape[1], topk + pool_size - 1});
    auto values = ms::Tensor(ms::TypeId::kNumberTypeFloat32, std::vector<int64_t>{0});
    const std::vector<int64_t> tails(shape[0], tail_count);
    const std::optional<std::vector<int64_t>> absent_lengths;
    const std::optional<ms::Tensor> absent;
    const std::string layout = "BSND";
    ms::TensorToDevice(query, key, weights);
    ms::TensorAllocate({indices, values});
    // The adapter consumes complete-block slots and builds each query's causal tail.
    MS_DISPATCH_ACLNN(aclnnPoolKeyIndexerV2, query, key, weights, tails, absent_lengths, absent_lengths,
        absent, absent, absent, topk, pool_size, layout, layout, int64_t{3}, int64_t{-1}, false, int64_t{-1}, int64_t{-1},
        int64_t{0}, indices, values);
    return indices;
}

MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
    m.def("npu_pool_key_indexer", PYBOOST_CALLER(1, custom::npu_pool_key_indexer));
}
}  // namespace custom
