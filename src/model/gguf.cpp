#include "quantbyskill/gguf.hpp"

#include <gguf.h>
#include <openssl/evp.h>

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace quantbyskill {

struct GgufModel::State {
    struct CloseFile {
        void operator()(FILE* file) const { std::fclose(file); }
    };
    std::unique_ptr<FILE, CloseFile> file;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header{nullptr, gguf_free};
    std::vector<Tensor> tensors;
    struct stat identity {};
};

namespace {

struct stat file_info(FILE* file) {
    struct stat result {};
    if (fstat(fileno(file), &result) != 0 || !S_ISREG(result.st_mode) || result.st_size < 0) {
        throw std::runtime_error("expected a readable, regular GGUF file");
    }
    return result;
}

bool same_time(const timespec& a, const timespec& b) {
    return a.tv_sec == b.tv_sec && a.tv_nsec == b.tv_nsec;
}

}  // namespace

GgufModel::GgufModel(const std::filesystem::path& path) : state_(std::make_unique<State>()) {
    state_->file.reset(std::fopen(path.c_str(), "rb"));
    if (!state_->file) {
        throw std::runtime_error("cannot open GGUF: " + path.string());
    }
    state_->identity = file_info(state_->file.get());

    if constexpr (std::endian::native != std::endian::little) {
        throw std::runtime_error("this GGUF adapter requires a little-endian host");
    }
    // Ask GGML for tensor descriptors only. The weight data is read on demand.
    ggml_context* descriptors = nullptr;
    state_->header.reset(gguf_init_from_file_ptr(state_->file.get(), {true, &descriptors}));
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> descriptor_owner(descriptors, ggml_free);
    if (!state_->header) {
        throw std::runtime_error("cannot read GGUF metadata: " + path.string());
    }

    const auto* header = state_->header.get();
    const auto data_offset = gguf_get_data_offset(header);
    const auto tensor_count = gguf_get_n_tensors(header);
    if (tensor_count > 0 && data_offset > size()) {
        throw std::runtime_error("truncated GGUF header padding");
    }
    // Check offsets against the data section before forming absolute file offsets.
    auto* layout = descriptors ? ggml_get_first_tensor(descriptors) : nullptr;
    for (std::int64_t i = 0; i < tensor_count; ++i) {
        const auto* name = gguf_get_tensor_name(header, i);
        const auto relative = gguf_get_tensor_offset(header, i);
        const auto bytes = gguf_get_tensor_size(header, i);
        if (!layout || std::string_view(layout->name) != name || ggml_nelements(layout) <= 0 ||
            bytes == 0 || relative > size() - data_offset || bytes > size() - data_offset - relative) {
            throw std::runtime_error("invalid, empty or truncated GGUF tensor: " + std::string(name));
        }
        state_->tensors.push_back({
            name, layout->type, {layout->ne, layout->ne + ggml_n_dims(layout)},
            static_cast<std::uint64_t>(ggml_nelements(layout)), data_offset + relative, bytes,
        });
        layout = ggml_get_next_tensor(descriptors, layout);
    }
    check_unchanged();
}

GgufModel::~GgufModel() = default;

const gguf_context& GgufModel::metadata() const {
    return *state_->header;
}

std::span<const Tensor> GgufModel::tensors() const {
    return state_->tensors;
}

const Tensor& GgufModel::tensor(std::string_view name) const {
    const auto item = std::ranges::find(state_->tensors, name, &Tensor::name);
    if (item == state_->tensors.end()) {
        throw std::runtime_error("tensor not found: " + std::string(name));
    }
    return *item;
}

std::uint64_t GgufModel::size() const {
    return static_cast<std::uint64_t>(state_->identity.st_size);
}

void GgufModel::read(std::uint64_t offset, std::span<std::byte> destination) const {
    if (offset > size() || destination.size() > size() - offset) {
        throw std::runtime_error("read outside the GGUF file");
    }
    // pread leaves the FILE cursor alone, including after a partial read.
    const int fd = fileno(state_->file.get());
    while (!destination.empty()) {
        const auto request = std::min(destination.size(),
            static_cast<std::size_t>(std::numeric_limits<ssize_t>::max()));
        const auto count = pread(fd, destination.data(), request, static_cast<off_t>(offset));
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            throw std::runtime_error("cannot read GGUF data at byte " + std::to_string(offset));
        }
        offset += static_cast<std::uint64_t>(count);
        destination = destination.subspan(static_cast<std::size_t>(count));
    }
}

void GgufModel::check_unchanged() const {
    // Check the open descriptor for changes to the file we actually read.
    const auto current = file_info(state_->file.get());
    const auto& original = state_->identity;
#ifdef __APPLE__
    const bool times_match = same_time(current.st_mtimespec, original.st_mtimespec) &&
                             same_time(current.st_ctimespec, original.st_ctimespec);
#else
    const bool times_match = same_time(current.st_mtim, original.st_mtim) &&
                             same_time(current.st_ctim, original.st_ctim);
#endif
    if (current.st_size != original.st_size || !times_match) {
        throw std::runtime_error("GGUF changed during processing");
    }
}

std::string GgufModel::sha256() const {
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("cannot initialize SHA-256");
    }
    std::vector<std::byte> page(1024 * 1024);
    for (std::uint64_t offset = 0; offset < size();) {
        const auto bytes = static_cast<std::size_t>(std::min<std::uint64_t>(page.size(), size() - offset));
        read(offset, std::span(page).first(bytes));
        if (EVP_DigestUpdate(hash.get(), page.data(), bytes) != 1) {
            throw std::runtime_error("cannot update SHA-256");
        }
        offset += bytes;
    }

    std::array<unsigned char, 32> digest{};
    unsigned int length = 0;
    if (EVP_DigestFinal_ex(hash.get(), digest.data(), &length) != 1 || length != digest.size()) {
        throw std::runtime_error("cannot finalize SHA-256");
    }
    std::string hex;
    hex.reserve(2 * digest.size());
    const char* digits = "0123456789abcdef";
    for (const auto byte : digest) {
        hex.push_back(digits[byte >> 4]);
        hex.push_back(digits[byte & 15]);
    }
    check_unchanged();
    return hex;
}

bool can_decode(ggml_type type) {
    if (type < 0 || type >= GGML_TYPE_COUNT) {
        return false;
    }
    return type == GGML_TYPE_F32 || ggml_get_type_traits(type)->to_float != nullptr;
}

void decode(ggml_type type, std::span<const std::byte> encoded, std::span<float> output) {
    if (!can_decode(type)) {
        throw std::runtime_error("GGML tensor type has no float decoder");
    }
    const auto* traits = ggml_get_type_traits(type);
    const auto block = static_cast<std::size_t>(traits->blck_size);
    if (output.size() % block != 0 || encoded.size() % traits->type_size != 0 ||
        encoded.size() / traits->type_size != output.size() / block) {
        throw std::runtime_error("invalid block length for GGML decoding");
    }
    if (output.empty()) {
        return;
    }
    if (type == GGML_TYPE_F32) {
        std::memcpy(output.data(), encoded.data(), encoded.size());
    } else {
        traits->to_float(encoded.data(), output.data(), static_cast<std::int64_t>(output.size()));
    }
}

}  // namespace quantbyskill
