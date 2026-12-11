#include "quantbyskill/imatrix.hpp"

#include <gguf.h>

#include <cmath>
#include <stdexcept>

namespace quantbyskill {

std::unordered_map<std::string, ActivationEnergy> read_dense_imatrix(
    const GgufModel& model, const GgufModel& imatrix) {
    const auto* header = &imatrix.metadata();
    const auto kind = gguf_find_key(header, "general.type");
    if (kind < 0 || gguf_get_kv_type(header, kind) != GGUF_TYPE_STRING ||
        std::string_view(gguf_get_val_str(header, kind)) != "imatrix") {
        throw std::runtime_error("expected a GGUF importance matrix");
    }

    constexpr std::string_view suffix = ".in_sum2";
    std::unordered_map<std::string, ActivationEnergy> result;
    for (const auto& sum : imatrix.tensors()) {
        if (!sum.name.ends_with(suffix)) {
            continue;
        }
        const auto name = sum.name.substr(0, sum.name.size() - suffix.size());
        const auto& weight = model.tensor(name);
        const auto& counts = imatrix.tensor(name + ".counts");
        if (weight.shape.size() != 2 || sum.type != GGML_TYPE_F32 || sum.shape.size() != 1 ||
            sum.shape.front() != weight.shape.front() || counts.type != GGML_TYPE_F32 ||
            counts.elements != 1) {
            throw std::runtime_error("iMatrix does not match the dense tensor layout: " + name);
        }

        float count{};
        imatrix.read(counts.offset, std::as_writable_bytes(std::span(&count, 1)));
        if (!std::isfinite(count) || count < 1 || count >= 0x1p64 || std::trunc(count) != count) {
            throw std::runtime_error("invalid iMatrix observation count: " + name);
        }
        // The collector stores sums of squares. Scoring uses mean energy per input channel.
        std::vector<float> values(static_cast<std::size_t>(sum.elements));
        imatrix.read(sum.offset, std::as_writable_bytes(std::span(values)));
        for (auto& value : values) {
            if (!std::isfinite(value) || value < 0) {
                throw std::runtime_error("invalid iMatrix channel energy: " + name);
            }
            value /= count;
        }
        result.emplace(name, ActivationEnergy{static_cast<std::uint64_t>(count), std::move(values)});
    }
    if (result.empty()) {
        throw std::runtime_error("iMatrix has no dense activation energies");
    }
    imatrix.check_unchanged();
    return result;
}

}  // namespace quantbyskill
