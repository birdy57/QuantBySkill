#include "quantbyskill/backend.hpp"
#include "matrix.hpp"

#include <algorithm>

namespace quantbyskill {

std::vector<double> ReferenceBackend::matvec(const GgufModel& model, const Tensor& matrix,
                                             std::span<const float> input) const {
    validate_matvec(matrix, input);
    if (!can_decode(matrix.type)) {
        throw std::runtime_error("reference backend cannot decode that tensor type");
    }
    const auto* traits = ggml_get_type_traits(matrix.type);
    const auto block = static_cast<std::size_t>(traits->blck_size);
    // Tile on block boundaries and accumulate with the original input in double precision.
    const auto tile = std::min(input.size(), (16384 / block) * block);
    const auto row_bytes = input.size() / block * traits->type_size;
    std::vector<std::byte> encoded(tile / block * traits->type_size);
    std::vector<float> decoded(tile);
    std::vector<double> output(static_cast<std::size_t>(matrix.shape[1]));

    for (std::size_t row = 0; row < output.size(); ++row) {
        for (std::size_t col = 0; col < input.size();) {
            const auto count = std::min(tile, input.size() - col);
            const auto bytes = std::span(encoded).first(count / block * traits->type_size);
            model.read(matrix.offset + row * row_bytes + col / block * traits->type_size, bytes);
            decode(matrix.type, bytes, std::span(decoded).first(count));
            for (std::size_t i = 0; i < count; ++i) {
                output[row] += static_cast<double>(decoded[i]) * input[col + i];
            }
            col += count;
        }
    }
    model.check_unchanged();
    return output;
}

}  // namespace quantbyskill
