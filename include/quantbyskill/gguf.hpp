#pragma once

#include <ggml.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct gguf_context;

namespace quantbyskill {

struct Tensor {
    std::string name;
    ggml_type type;
    std::vector<std::int64_t> shape;
    std::uint64_t elements;
    std::uint64_t offset;
    std::uint64_t bytes;
};

class GgufModel {
public:
    explicit GgufModel(const std::filesystem::path& path);
    ~GgufModel();

    const gguf_context& metadata() const;
    std::span<const Tensor> tensors() const;
    const Tensor& tensor(std::string_view name) const;
    std::uint64_t size() const;
    void read(std::uint64_t offset, std::span<std::byte> destination) const;
    std::string sha256() const;
    void check_unchanged() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

bool can_decode(ggml_type type);
void decode(ggml_type type, std::span<const std::byte> encoded, std::span<float> output);

}  // namespace quantbyskill
