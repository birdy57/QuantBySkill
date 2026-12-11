#include "quantbyskill/backend.hpp"
#include "quantbyskill/profile.hpp"
#include "quantbyskill/score.hpp"

#include <gguf.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct TestDirectory {
    char path[32] = "/tmp/quantbyskill-test-XXXXXX";

    TestDirectory() {
        require(mkdtemp(path) != nullptr, "cannot create test directory");
    }

    ~TestDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

void test_quantized_matvec(const std::filesystem::path& path) {
    constexpr std::int64_t columns = 256;
    constexpr std::int64_t rows = 4;
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({4 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    require(ctx && gguf, "cannot create GGUF fixture");

    std::vector<float> source(columns * rows, 0.5F);
    auto* original = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, columns, rows);
    ggml_set_name(original, "original");
    original->data = source.data();
    gguf_add_tensor(gguf.get(), original);

    std::vector<std::vector<std::byte>> payloads;
    for (const auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        auto* tensor = ggml_new_tensor_2d(ctx.get(), type, columns, rows);
        auto& payload = payloads.emplace_back(ggml_nbytes(tensor));
        const auto written = ggml_quantize_chunk(type, source.data(), payload.data(),
                                                 0, rows, columns, nullptr);
        require(written == payload.size(), "wrong encoded size");
        ggml_set_name(tensor, ggml_type_name(type));
        tensor->data = payload.data();
        gguf_add_tensor(gguf.get(), tensor);
    }
    require(gguf_write_to_file(gguf.get(), path.c_str(), false), "cannot write fixture");

    const quantbyskill::GgufModel model(path);
    require(model.tensors().size() == 4, "missing tensors");
    const auto scores = quantbyskill::score_tensor(model, model.tensor("original"));
    require(scores.size() == 5, "wrong codec candidates");
    require(scores[1].type == GGML_TYPE_Q4_K && scores[1].bytes == rows * 144, "wrong Q4_K payload size");
    require(scores[4].type == GGML_TYPE_Q8_0 && scores[4].bytes == rows * 8 * 34, "wrong Q8_0 payload size");
    for (const auto& score : scores) {
        require(score.relative_l2 && *score.relative_l2 < 0.004, "wrong codec reconstruction error");
        require(score.mean_squared_error < 1e-5, "wrong codec MSE");
    }
    std::vector<float> input(columns, 1.0F);
    for (const auto& matrix : model.tensors().subspan(1)) {
        const auto profile = quantbyskill::profile_tensor(model, matrix);
        require(profile.weights && profile.weights->finite == columns * rows, "wrong decoded count");
        require(profile.stored_exponents.empty(), "quantized blocks have no raw exponent histogram");
        require(std::abs(profile.weights->mean - 0.5) < 0.002, "wrong decoded mean");
        const auto reference = quantbyskill::ReferenceBackend{}.matvec(model, matrix, input);
        const auto actual = quantbyskill::CpuBackend{}.matvec(model, matrix, input, 2);
        require(actual.size() == rows && reference.size() == rows, "wrong matvec dimensions");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            require(std::abs(reference[i] - 128) < 0.5, "decoded dot differs from independent oracle");
            require(std::abs(actual[i] - reference[i]) < 0.1, "CPU dot differs from FP64");
        }
    }
}

}  // namespace

int main() {
    try {
        const TestDirectory directory;
        test_quantized_matvec(std::filesystem::path(directory.path) / "quantized.gguf");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
