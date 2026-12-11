#include "quantbyskill/backend.hpp"
#include "quantbyskill/gguf.hpp"
#include "quantbyskill/imatrix.hpp"
#include "quantbyskill/profile.hpp"
#include "quantbyskill/score.hpp"

#include <gguf.h>
#include <ggml-cpu.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string_view>

namespace {

using quantbyskill::GgufModel;
using quantbyskill::Tensor;

constexpr std::string_view usage = R"(Usage:
  quantbyskill hardware
  quantbyskill inspect MODEL.gguf
  quantbyskill validate MODEL.gguf
  quantbyskill profile MODEL.gguf [TENSOR]   # .nprof JSON Lines on stdout
  quantbyskill score MODEL.gguf TENSOR
  quantbyskill candidates MODEL.gguf IMATRIX.gguf
  quantbyskill probe MODEL.gguf TENSOR [THREADS]
)";

constexpr auto boolean(bool value) {
    return value ? "true" : "false";
}

void string(std::string_view value) {
    std::cout << '"';
    constexpr char hex[] = "0123456789abcdef";
    for (const unsigned char c : value) {
        if (c == '"' || c == '\\') {
            std::cout << '\\' << static_cast<char>(c);
        } else if (c < 32) {
            std::cout << "\\u00" << hex[c >> 4] << hex[c & 15];
        } else {
            std::cout << static_cast<char>(c);
        }
    }
    std::cout << '"';
}

void number(double value) {
    if (std::isfinite(value)) {
        std::cout << value;
    } else {
        std::cout << "null";
    }
}

template<class T>
void array(const std::vector<T>& values) {
    std::cout << '[';
    std::string_view separator;
    for (const auto value : values) {
        std::cout << separator << value;
        separator = ",";
    }
    std::cout << ']';
}

void tensor_fields(const Tensor& tensor) {
    std::cout << "\"name\":";
    string(tensor.name);
    std::cout << ",\"type\":";
    string(ggml_type_name(tensor.type));
    std::cout << ",\"shape\":";
    array(tensor.shape);
    std::cout << ",\"elements\":" << tensor.elements << ",\"offset\":" << tensor.offset
              << ",\"bytes\":" << tensor.bytes;
}

void metadata_value(const gguf_context* header, std::int64_t index, gguf_type type) {
    switch (type) {
        case GGUF_TYPE_UINT8: std::cout << +gguf_get_val_u8(header, index); break;
        case GGUF_TYPE_INT8: std::cout << +gguf_get_val_i8(header, index); break;
        case GGUF_TYPE_UINT16: std::cout << gguf_get_val_u16(header, index); break;
        case GGUF_TYPE_INT16: std::cout << gguf_get_val_i16(header, index); break;
        case GGUF_TYPE_UINT32: std::cout << gguf_get_val_u32(header, index); break;
        case GGUF_TYPE_INT32: std::cout << gguf_get_val_i32(header, index); break;
        case GGUF_TYPE_UINT64: std::cout << gguf_get_val_u64(header, index); break;
        case GGUF_TYPE_INT64: std::cout << gguf_get_val_i64(header, index); break;
        case GGUF_TYPE_FLOAT32: number(gguf_get_val_f32(header, index)); break;
        case GGUF_TYPE_FLOAT64: number(gguf_get_val_f64(header, index)); break;
        case GGUF_TYPE_BOOL: std::cout << boolean(gguf_get_val_bool(header, index)); break;
        case GGUF_TYPE_STRING: string(gguf_get_val_str(header, index)); break;
        case GGUF_TYPE_ARRAY:
            std::cout << "{\"element_type\":";
            string(gguf_type_name(gguf_get_arr_type(header, index)));
            std::cout << ",\"count\":" << gguf_get_arr_n(header, index) << '}';
            break;
        default: throw std::runtime_error("unknown GGUF metadata type");
    }
}

void inspect(const GgufModel& model) {
    const auto* header = &model.metadata();
    std::cout << "{\"version\":" << gguf_get_version(header) << ",\"file_bytes\":" << model.size()
              << ",\"alignment\":" << gguf_get_alignment(header)
              << ",\"data_offset\":" << gguf_get_data_offset(header) << ",\"metadata\":[";
    std::string_view separator;
    for (std::int64_t i = 0; i < gguf_get_n_kv(header); ++i) {
        const auto type = gguf_get_kv_type(header, i);
        std::cout << separator << "{\"key\":";
        string(gguf_get_key(header, i));
        std::cout << ",\"type\":";
        string(gguf_type_name(type));
        std::cout << ",\"value\":";
        metadata_value(header, i, type);
        std::cout << '}';
        separator = ",";
    }
    std::cout << "],\"tensors\":[";
    separator = "";
    for (const auto& tensor : model.tensors()) {
        std::cout << separator << '{';
        tensor_fields(tensor);
        std::cout << '}';
        separator = ",";
    }
    model.check_unchanged();
    std::cout << "]}\n";
}

void weights(const std::optional<quantbyskill::WeightStatistics>& stats) {
    if (!stats) {
        std::cout << "null";
        return;
    }
    const auto& s = *stats;
    std::cout << "{\"finite\":" << s.finite << ",\"nan\":" << s.nan
              << ",\"positive_infinity\":" << s.positive_infinity
              << ",\"negative_infinity\":" << s.negative_infinity
              << ",\"zeros\":" << s.zeros << ",\"near_zero\":" << s.near_zero
              << ",\"outliers\":" << s.outliers;
    const auto field = [&](std::string_view key, double value) {
        std::cout << ",\"" << key << "\":";
        if (s.finite > 0) {
            number(value);
        } else {
            std::cout << "null";
        }
    };
    field("min", s.minimum);
    field("max", s.maximum);
    field("mean", s.mean);
    field("population_variance", s.population_variance);
    std::cout << '}';
}

void profile(const GgufModel& model, std::string_view name, bool selected) {
    const auto tensors = selected ? std::span(&model.tensor(name), 1) : model.tensors();
    const auto sha256 = model.sha256();
    const auto* header = &model.metadata();
    std::cout << "{\"record\":\"header\",\"format\":\"nprof\",\"schema\":1,\"scope\":\"static\","
                 "\"sha256\":\"" << sha256 << "\",\"file_bytes\":" << model.size()
              << ",\"gguf_version\":" << gguf_get_version(header)
              << ",\"tensor_count\":" << tensors.size()
              << ",\"file_tensor_count\":" << model.tensors().size() << ",\"architecture\":";
    const auto arch = gguf_find_key(header, "general.architecture");
    if (arch >= 0 && gguf_get_kv_type(header, arch) == GGUF_TYPE_STRING) {
        string(gguf_get_val_str(header, arch));
    } else {
        std::cout << "null";
    }
    std::cout << ",\"near_zero_threshold\":" << quantbyskill::near_zero_threshold
              << ",\"outlier_sigma\":" << quantbyskill::outlier_sigma << "}\n";

    for (const auto& tensor : tensors) {
        const auto stats = quantbyskill::profile_tensor(model, tensor);
        std::cout << "{\"record\":\"tensor\",";
        tensor_fields(tensor);
        std::cout << ",\"byte_entropy_bits\":" << stats.byte_entropy_bits << ",\"stored_exponents\":";
        array(stats.stored_exponents);
        std::cout << ",\"weights\":";
        weights(stats.weights);
        std::cout << "}\n";
    }
    model.check_unchanged();
    std::cout << "{\"record\":\"complete\",\"tensor_count\":" << tensors.size() << "}\n";
}

void hardware() {
    const auto cpu = quantbyskill::cpu_capabilities();
    std::cout << "{\"sse\":" << boolean(cpu.sse) << ",\"avx\":" << boolean(cpu.avx)
              << ",\"avx2\":" << boolean(cpu.avx2) << ",\"fma\":" << boolean(cpu.fma)
              << ",\"avx_vnni\":" << boolean(cpu.avx_vnni) << ",\"avx512\":" << boolean(cpu.avx512)
              << ",\"avx512_vnni\":" << boolean(cpu.avx512_vnni)
              << ",\"amx_tile\":" << boolean(cpu.amx_tile) << ",\"amx_int8\":" << boolean(cpu.amx_int8)
              << ",\"amx_process_permission\":" << boolean(cpu.amx_process_permission)
              << ",\"neon\":" << boolean(cpu.neon) << ",\"sve\":" << boolean(cpu.sve)
              << ",\"ggml_compiled_avx2\":" << boolean(ggml_cpu_has_avx2() != 0)
              << ",\"ggml_compiled_avx_vnni\":" << boolean(ggml_cpu_has_avx_vnni() != 0) << "}\n";
}

int positive_integer(std::string_view argument) {
    int value{};
    const auto parsed = std::from_chars(argument.data(), argument.data() + argument.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != argument.data() + argument.size() || value <= 0) {
        throw std::runtime_error("expected a positive thread count");
    }
    return value;
}

void codec_scores(std::span<const quantbyskill::CodecScore> scores, bool calibrated) {
    std::cout << '[';
    std::string_view separator;
    for (const auto& candidate : scores) {
        std::cout << separator << "{\"type\":";
        string(ggml_type_name(candidate.type));
        std::cout << ",\"bytes\":" << candidate.bytes << ",\"mse\":" << candidate.mean_squared_error
                  << ",\"max_abs_error\":" << candidate.max_abs_error << ",\"relative_l2\":";
        if (candidate.relative_l2) {
            number(*candidate.relative_l2);
        } else {
            std::cout << "null";
        }
        if (calibrated) {
            std::cout << ",\"relative_activation_l2\":";
            if (candidate.relative_activation_l2) {
                number(*candidate.relative_activation_l2);
            } else {
                std::cout << "null";
            }
        }
        std::cout << '}';
        separator = ",";
    }
    std::cout << ']';
}

void score(const GgufModel& model, const Tensor& tensor) {
    const auto scores = quantbyskill::score_tensor(model, tensor);
    std::cout << '{';
    tensor_fields(tensor);
    std::cout << ",\"candidates\":";
    codec_scores(scores, false);
    std::cout << "}\n";
}

void candidates(const GgufModel& model, const GgufModel& imatrix) {
    const auto energy = quantbyskill::read_dense_imatrix(model, imatrix);
    std::cout << "{\"schema\":1,\"ggml_revision\":\"" << QUANTBYSKILL_GGML_REVISION
              << "\",\"model_sha256\":\"" << model.sha256()
              << "\",\"imatrix_sha256\":\"" << imatrix.sha256() << "\",\"tensors\":[";
    std::string_view separator;
    for (const auto& tensor : model.tensors()) {
        std::cout << separator << '{';
        tensor_fields(tensor);
        const auto item = energy.find(tensor.name);
        if (item != energy.end()) {
            const auto& activation = item->second;
            std::vector<quantbyskill::CodecScore> scores;
            if (tensor.shape.front() % ggml_blck_size(GGML_TYPE_Q4_0) == 0 &&
                std::ranges::any_of(activation.mean_square, [](float value) { return value > 0; })) {
                scores = quantbyskill::score_tensor(model, tensor, quantbyskill::mixed_precision_types,
                                               activation.mean_square);
            }
            std::cout << ",\"observations\":" << activation.observations << ",\"candidates\":";
            codec_scores(scores, true);
        } else {
            std::cout << ",\"observations\":0,\"candidates\":[]";
        }
        std::cout << '}';
        separator = ",";
    }
    model.check_unchanged();
    imatrix.check_unchanged();
    std::cout << "]}\n";
}

void probe(const GgufModel& model, const Tensor& tensor, int threads) {
    if (tensor.shape.size() != 2) {
        throw std::runtime_error("expected a 2D tensor");
    }
    std::vector<float> input(static_cast<std::size_t>(tensor.shape.front()));
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 11.0F;
    }
    const auto reference = quantbyskill::ReferenceBackend{}.matvec(model, tensor, input);
    if (std::ranges::any_of(reference, [](double value) { return !std::isfinite(value); })) {
        throw std::runtime_error("matrix-vector reference returned non-finite results");
    }
    const auto cpu = quantbyskill::CpuBackend{}.matvec(model, tensor, input, threads);
    double max_error{};
    double squared_error{};
    double squared_reference{};
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        if (!std::isfinite(cpu[i])) {
            throw std::runtime_error("GGML CPU returned non-finite results");
        }
        const auto error = static_cast<double>(cpu[i]) - reference[i];
        max_error = std::max(max_error, std::abs(error));
        squared_error += error * error;
        squared_reference += reference[i] * reference[i];
    }
    std::cout << '{';
    tensor_fields(tensor);
    std::cout << ",\"threads\":" << threads << ",\"max_abs_error\":" << max_error
              << ",\"rmse\":" << std::sqrt(squared_error / cpu.size()) << ",\"relative_l2\":";
    if (squared_reference > 0) {
        number(std::sqrt(squared_error / squared_reference));
    } else {
        std::cout << "null";
    }
    std::cout << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::cout.imbue(std::locale::classic());
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::cout.exceptions(std::ios::badbit | std::ios::failbit);
    const auto command = argc > 1 ? std::string_view(argv[1]) : "--help";
    try {
        if (argc <= 2 && (command == "--help" || command == "-h")) {
            std::cout << usage;
        } else if (argc == 2 && command == "hardware") {
            hardware();
        } else if (argc == 3 && command == "inspect") {
            inspect(GgufModel(argv[2]));
        } else if (argc == 3 && command == "validate") {
            const GgufModel model(argv[2]);
            std::cout << "{\"structural_validation\":true,\"tensors\":" << model.tensors().size() << "}\n";
        } else if ((argc == 3 || argc == 4) && command == "profile") {
            profile(GgufModel(argv[2]), argc == 4 ? argv[3] : "", argc == 4);
        } else if (argc == 4 && command == "score") {
            const GgufModel model(argv[2]);
            score(model, model.tensor(argv[3]));
        } else if (argc == 4 && command == "candidates") {
            const GgufModel model(argv[2]);
            candidates(model, GgufModel(argv[3]));
        } else if ((argc == 4 || argc == 5) && command == "probe") {
            const GgufModel model(argv[2]);
            probe(model, model.tensor(argv[3]), argc == 5 ? positive_integer(argv[4]) : 1);
        } else {
            std::cerr << usage;
            return 2;
        }
        std::cout.flush();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "quantbyskill: " << error.what() << '\n';
        return 1;
    }
}
