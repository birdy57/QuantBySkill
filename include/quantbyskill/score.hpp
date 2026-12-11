#pragma once

#include "quantbyskill/gguf.hpp"

#include <array>
#include <optional>

namespace quantbyskill {

struct CodecScore {
    ggml_type type;
    std::uint64_t bytes;
    double mean_squared_error;
    double max_abs_error;
    std::optional<double> relative_l2;
    std::optional<double> relative_activation_l2;
};

inline constexpr std::array standard_score_types{
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
inline constexpr std::array mixed_precision_types{
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_1,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};

std::vector<CodecScore> score_tensor(const GgufModel& model, const Tensor& tensor,
                                    std::span<const ggml_type> types = standard_score_types,
                                    std::span<const float> importance = {});

}  // namespace quantbyskill
