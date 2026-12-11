#pragma once

#include "quantbyskill/gguf.hpp"

#include <cmath>
#include <stdexcept>

namespace quantbyskill {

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

}  // namespace quantbyskill
