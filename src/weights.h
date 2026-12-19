// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "breakbone/decompiler.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bb {

struct Tensor {
    std::array<std::uint32_t, 4> shape{0, 0, 0, 0};
    std::uint8_t ndim = 0;
    std::vector<float> data;

    std::size_t numel() const noexcept { return data.size(); }
    const float* ptr() const noexcept { return data.data(); }
};

struct Weights::Storage {
    std::array<float, kTranscribeClasses> thresholds{0.40f, 0.48f, 0.48f, 0.44f, 0.44f, 0.48f, 0.48f, 0.48f};
    std::unordered_map<std::string, Tensor> tensors;

    const Tensor& require(std::string_view name, std::initializer_list<std::uint32_t> expectedShape) const;
};

} // namespace bb
