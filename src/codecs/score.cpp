#include "quantbyskill/score.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace quantbyskill {

std::vector<CodecScore> score_tensor(const GgufModel& model, const Tensor& tensor,
                                    std::span<const ggml_type> types,
                                    std::span<const float> importance) {
    if (tensor.type != GGML_TYPE_F32 && tensor.type != GGML_TYPE_F16 && tensor.type != GGML_TYPE_BF16) {
        throw std::runtime_error("codec scoring needs original F32, F16 or BF16 weights");
    }
    const auto columns = tensor.shape.front();
    const bool weighted = !importance.empty();
    if (weighted && (importance.size() != static_cast<std::size_t>(columns) ||
        std::ranges::any_of(importance, [](float value) { return !std::isfinite(value) || value < 0; }))) {
        throw std::runtime_error("invalid channel weights for GGML codec scoring");
    }
    const auto rows = tensor.elements / columns;
    const auto row_bytes = ggml_row_size(tensor.type, columns);
    std::vector<std::byte> source_data(row_bytes);
    std::vector<float> original(columns);
    std::vector<float> reconstructed(columns);

    struct Candidate {
        ggml_type type;
        std::vector<std::byte> data;
        double squared_error{};
        double weighted_squared_error{};
        double max_abs_error{};
    };
    // GGML encodes whole blocks within each row. A block cannot straddle two rows.
    std::vector<Candidate> candidates;
    for (const auto type : types) {
        if (std::ranges::find(mixed_precision_types, type) == mixed_precision_types.end()) {
            throw std::runtime_error("unsupported GGML codec candidate");
        }
        if (columns % ggml_blck_size(type) == 0) {
            candidates.push_back({type, std::vector<std::byte>(ggml_row_size(type, columns))});
        }
    }
    if (candidates.empty()) {
        throw std::runtime_error("row width is incompatible with the available GGML codecs");
    }

    double squared_reference = 0;
    // Diagonal activation energies approximate output error with one weight per input channel.
    double weighted_squared_reference = 0;
    for (std::uint64_t row = 0; row < rows; ++row) {
        model.read(tensor.offset + row * row_bytes, source_data);
        decode(tensor.type, source_data, original);
        for (std::size_t i = 0; i < original.size(); ++i) {
            const double value = original[i];
            if (!std::isfinite(value)) {
                throw std::runtime_error("codec scoring needs finite source weights");
            }
            squared_reference += value * value;
            if (weighted) {
                weighted_squared_reference += importance[i] * value * value;
            }
        }
        for (auto& candidate : candidates) {
            const auto bytes = ggml_quantize_chunk(candidate.type, original.data(),
                                                    candidate.data.data(), 0, 1, columns,
                                                    weighted ? importance.data() : nullptr);
            if (bytes != candidate.data.size() ||
                !ggml_validate_row_data(candidate.type, candidate.data.data(), bytes)) {
                throw std::runtime_error("GGML produced invalid encoded data for " +
                                         std::string(ggml_type_name(candidate.type)));
            }
            decode(candidate.type, candidate.data, reconstructed);
            for (std::size_t i = 0; i < original.size(); ++i) {
                const auto error = static_cast<double>(reconstructed[i]) - original[i];
                candidate.squared_error += error * error;
                if (weighted) {
                    candidate.weighted_squared_error += importance[i] * error * error;
                }
                candidate.max_abs_error = std::max(candidate.max_abs_error, std::abs(error));
            }
        }
    }
    model.check_unchanged();

    std::vector<CodecScore> scores;
    for (const auto& candidate : candidates) {
        std::optional<double> relative_l2;
        if (squared_reference > 0) {
            relative_l2 = std::sqrt(candidate.squared_error / squared_reference);
        }
        std::optional<double> relative_activation_l2;
        if (weighted_squared_reference > 0) {
            relative_activation_l2 = std::sqrt(candidate.weighted_squared_error / weighted_squared_reference);
        }
        scores.push_back({candidate.type, candidate.data.size() * rows,
                          candidate.squared_error / static_cast<double>(tensor.elements),
                          candidate.max_abs_error, relative_l2, relative_activation_l2});
    }
    return scores;
}

}  // namespace quantbyskill
