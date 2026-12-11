#include "quantbyskill/profile.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace quantbyskill {
namespace {

double entropy(const std::array<std::uint64_t, 256>& histogram, std::uint64_t total) {
    double bits = 0;
    for (const auto count : histogram) {
        if (count != 0) {
            const double p = static_cast<double>(count) / static_cast<double>(total);
            bits -= p * std::log2(p);
        }
    }
    return bits;
}

void add_weight(WeightStatistics& stats, double& m2, float value) {
    if (std::isnan(value)) {
        ++stats.nan;
        return;
    }
    if (std::isinf(value)) {
        if (value > 0) {
            ++stats.positive_infinity;
        } else {
            ++stats.negative_infinity;
        }
        return;
    }

    ++stats.finite;
    stats.zeros += value == 0;
    stats.near_zero += std::abs(value) <= near_zero_threshold;
    if (stats.finite == 1) {
        stats.minimum = stats.maximum = value;
    }
    stats.minimum = std::min<double>(stats.minimum, value);
    stats.maximum = std::max<double>(stats.maximum, value);
    // Welford's update keeps the variance stable without retaining the samples.
    const double delta = value - stats.mean;
    stats.mean += delta / static_cast<double>(stats.finite);
    m2 += delta * (value - stats.mean);
}

std::size_t exponent_bins(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16: return 32;
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32: return 256;
        default: return 0;
    }
}

void count_exponents(ggml_type type, std::span<const std::byte> bytes,
                     std::vector<std::uint64_t>& histogram) {
    std::size_t width = 2;
    std::size_t shift = 7;
    if (type == GGML_TYPE_F32) {
        width = 4;
        shift = 23;
    } else if (type == GGML_TYPE_F16) {
        shift = 10;
    }
    for (std::size_t i = 0; i < bytes.size(); i += width) {
        std::uint32_t bits = 0;
        for (std::size_t j = 0; j < width; ++j) {
            bits |= std::to_integer<std::uint32_t>(bytes[i + j]) << (8 * j);
        }
        ++histogram[(bits >> shift) & (histogram.size() - 1)];
    }
}

}  // namespace

TensorProfile profile_tensor(const GgufModel& model, const Tensor& tensor) {
    TensorProfile result;
    // Only the stored float formats expose a separate exponent for each weight.
    result.stored_exponents.resize(exponent_bins(tensor.type));

    const auto* traits = ggml_get_type_traits(tensor.type);
    const auto block = static_cast<std::size_t>(traits->blck_size);
    // Keep chunk boundaries on codec blocks so each slice can be decoded on its own.
    const auto blocks_per_chunk = std::max<std::size_t>(1, (64 * 1024) / traits->type_size);
    std::vector<std::byte> bytes(blocks_per_chunk * traits->type_size);
    std::vector<float> decoded;
    if (can_decode(tensor.type)) {
        result.weights.emplace();
        decoded.resize(blocks_per_chunk * block);
    }

    const auto scan = [&](auto&& visit) {
        for (std::uint64_t offset = 0; offset < tensor.bytes;) {
            const auto count = static_cast<std::size_t>(
                std::min<std::uint64_t>(bytes.size(), tensor.bytes - offset));
            const auto encoded = std::span(bytes).first(count);
            model.read(tensor.offset + offset, encoded);
            auto values = std::span(decoded);
            if (result.weights) {
                values = values.first(count / traits->type_size * block);
                decode(tensor.type, encoded, values);
            }
            visit(encoded, values);
            offset += count;
        }
    };

    double m2 = 0;
    std::array<std::uint64_t, 256> histogram{};
    scan([&](auto encoded, auto values) {
        for (const auto byte : encoded) {
            ++histogram[std::to_integer<unsigned int>(byte)];
        }
        if (!result.stored_exponents.empty()) {
            count_exponents(tensor.type, encoded, result.stored_exponents);
        }
        for (const auto value : values) {
            add_weight(*result.weights, m2, value);
        }
    });
    result.byte_entropy_bits = entropy(histogram, tensor.bytes);

    if (result.weights && result.weights->finite > 0) {
        auto& stats = *result.weights;
        stats.population_variance = std::max(0.0, m2 / static_cast<double>(stats.finite));
        // The outlier cutoff needs the final mean and variance, so scan again.
        if (stats.population_variance > 0) {
            const double cutoff = outlier_sigma * std::sqrt(stats.population_variance);
            scan([&](auto, auto values) {
                for (const auto value : values) {
                    stats.outliers += std::isfinite(value) && std::abs(value - stats.mean) > cutoff;
                }
            });
        }
    }
    model.check_unchanged();
    return result;
}

}  // namespace quantbyskill
