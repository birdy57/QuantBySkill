#pragma once

#include "tensotrim/gguf.hpp"

#include <cmath>
#include <stdexcept>

namespace tensotrim {

inline void validate_matvec(const Tensor& matrix, std::span<const float> input) {
    if (matrix.shape.size() != 2 || static_cast<std::uint64_t>(matrix.shape.front()) != input.size()) {
        throw std::runtime_error("expected a 2D matrix with a matching input vector");
    }
    for (const float value : input) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("matrix-vector input must be finite");
        }
    }
}

}  // namespace tensotrim
