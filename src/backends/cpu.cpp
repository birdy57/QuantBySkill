#include "quantbyskill/backend.hpp"
#include "matrix.hpp"

#include <ggml-alloc.h>
#include <ggml-cpu.h>

#include <algorithm>

#if defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#if defined(__linux__)
#include <asm/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#elif defined(__linux__) && defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace quantbyskill {

CpuCapabilities cpu_capabilities() {
    CpuCapabilities cpu;
#if defined(__i386__) || defined(__x86_64__)
    unsigned int a{}, b{}, c{}, d{};
    if (!__get_cpuid(1, &a, &b, &c, &d)) {
        return cpu;
    }
    cpu.sse = (d & bit_SSE) != 0;
    // The CPU feature flags need the OS register-state check before AVX is usable.
    std::uint32_t xcr0 = 0;
    if (c & bit_OSXSAVE) {
        unsigned int high{};
        asm volatile("xgetbv" : "=a"(xcr0), "=d"(high) : "c"(0));
    }
    cpu.avx = (c & bit_AVX) && (xcr0 & 0x6) == 0x6;
    cpu.fma = cpu.avx && (c & bit_FMA);
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        cpu.avx2 = cpu.avx && (b & bit_AVX2);
        cpu.avx512 = cpu.avx && (xcr0 & 0xe6) == 0xe6 && (b & bit_AVX512F);
        cpu.avx512_vnni = cpu.avx512 && (c & (1u << 11));
        cpu.amx_tile = (d & (1u << 24)) != 0;
        cpu.amx_int8 = cpu.amx_tile && (d & (1u << 25));
        if (a >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d)) {
            cpu.avx_vnni = cpu.avx && (a & (1u << 4));
        }
#if defined(__linux__) && defined(ARCH_GET_XCOMP_PERM)
        unsigned long allowed = 0;
        cpu.amx_process_permission = cpu.amx_tile &&
            syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &allowed) == 0 &&
            (allowed & (1ul << 18));
#endif
    }
#elif defined(__linux__) && defined(__aarch64__)
    const auto flags = getauxval(AT_HWCAP);
    cpu.neon = (flags & HWCAP_ASIMD) != 0;
    cpu.sve = (flags & HWCAP_SVE) != 0;
#endif
    return cpu;
}

std::vector<float> CpuBackend::matvec(const GgufModel& model, const Tensor& matrix,
                                      std::span<const float> input, int threads) const {
    validate_matvec(matrix, input);
    if (threads <= 0 || threads > GGML_MAX_N_THREADS) {
        throw std::runtime_error("thread count is outside GGML's supported range");
    }

    // A quantized dot product may also need to pack the F32 input into a block format.
    const auto* traits = ggml_get_type_traits_cpu(matrix.type);
    if (!traits->vec_dot ||
        (traits->vec_dot_type != GGML_TYPE_F32 &&
         (!ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float ||
          input.size() % ggml_blck_size(traits->vec_dot_type) != 0))) {
        throw std::runtime_error("GGML CPU has no matching dot-product kernel for this tensor");
    }

    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_cpu_init(), ggml_backend_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({3 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}), ggml_free);
    if (!ctx || !backend) {
        throw std::runtime_error("cannot initialize the GGML CPU backend");
    }
    ggml_backend_cpu_set_n_threads(backend.get(), threads);
    auto* weights = ggml_new_tensor_2d(ctx.get(), matrix.type, matrix.shape[0], matrix.shape[1]);
    auto* activation = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, matrix.shape[0]);
    auto* result = ggml_mul_mat(ctx.get(), weights, activation);
    if (!ggml_backend_supports_op(backend.get(), result)) {
        throw std::runtime_error("GGML CPU cannot multiply this tensor");
    }
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    if (!buffer) {
        throw std::runtime_error("cannot allocate GGML CPU tensors");
    }

    // Copy packed weights directly into the backend buffer with one reusable page.
    std::vector<std::byte> page(1024 * 1024);
    for (std::uint64_t offset = 0; offset < matrix.bytes;) {
        const auto count = static_cast<std::size_t>(
            std::min<std::uint64_t>(page.size(), matrix.bytes - offset));
        const auto bytes = std::span(page).first(count);
        model.read(matrix.offset + offset, bytes);
        ggml_backend_tensor_set(weights, bytes.data(), offset, count);
        offset += count;
    }
    model.check_unchanged();
    ggml_backend_tensor_set(activation, input.data(), 0, input.size_bytes());
    if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("GGML CPU matrix-vector multiplication failed");
    }
    std::vector<float> output(static_cast<std::size_t>(matrix.shape[1]));
    ggml_backend_tensor_get(result, output.data(), 0, output.size() * sizeof(float));
    return output;
}

}  // namespace quantbyskill
