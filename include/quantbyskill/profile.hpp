#pragma once

#include "quantbyskill/gguf.hpp"

#include <optional>

namespace quantbyskill {

struct WeightStatistics {
    std::uint64_t finite{};
    std::uint64_t nan{};
    std::uint64_t positive_infinity{};
    std::uint64_t negative_infinity{};
    std::uint64_t zeros{};
    std::uint64_t near_zero{};
    std::uint64_t outliers{};
    double minimum{};
    double maximum{};
    double mean{};
    double population_variance{};
};

struct TensorProfile {
    double byte_entropy_bits{};
    std::optional<WeightStatistics> weights;
    std::vector<std::uint64_t> stored_exponents;
};

inline constexpr double near_zero_threshold = 1e-6;
inline constexpr double outlier_sigma = 6.0;

TensorProfile profile_tensor(const GgufModel& model, const Tensor& tensor);

}  // namespace quantbyskill
