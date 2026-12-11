#pragma once

#include "quantbyskill/gguf.hpp"

namespace quantbyskill {

struct CpuCapabilities {
    bool sse{};
    bool avx{};
    bool avx2{};
    bool fma{};
    bool avx_vnni{};
    bool avx512{};
    bool avx512_vnni{};
    bool amx_tile{};
    bool amx_int8{};
    bool amx_process_permission{};
    bool neon{};
    bool sve{};
};

CpuCapabilities cpu_capabilities();

class ReferenceBackend {
public:
    std::vector<double> matvec(const GgufModel& model, const Tensor& matrix,
                               std::span<const float> input) const;
};

class CpuBackend {
public:
    std::vector<float> matvec(const GgufModel& model, const Tensor& matrix,
                              std::span<const float> input, int threads) const;
};

}  // namespace quantbyskill
