#pragma once

#include "tensotrim/gguf.hpp"

#include <unordered_map>

namespace tensotrim {

struct ActivationEnergy {
    std::uint64_t observations;
    std::vector<float> mean_square;
};

std::unordered_map<std::string, ActivationEnergy> read_dense_imatrix(
    const GgufModel& model, const GgufModel& imatrix);

}  // namespace tensotrim
