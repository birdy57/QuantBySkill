include(FetchContent)

# This revision pins the embedded library. The external llama.cpp tools are pinned separately.
set(QUANTBYSKILL_LLAMA_REVISION 25eec6f32713886390debe9b03785aa82f015ce3)
set(QUANTBYSKILL_LLAMA_SOURCE "" CACHE PATH "Optional local llama.cpp Git checkout at the pinned revision")
option(QUANTBYSKILL_NATIVE "Build GGML for the build machine's CPU" OFF)

set(GGML_NATIVE ${QUANTBYSKILL_NATIVE})
if(NOT QUANTBYSKILL_NATIVE)
    # Build the default library without instructions that depend on the build host.
    foreach(feature SSE42 AVX AVX_VNNI AVX2 BMI2 FMA F16C AVX512 AVX512_VBMI
                    AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8 AMX_BF16)
        set(GGML_${feature} OFF)
    endforeach()
endif()
set(GGML_CCACHE OFF)
set(GGML_CUDA OFF)
set(GGML_BUILD_TESTS OFF)
set(GGML_BUILD_EXAMPLES OFF)

if(QUANTBYSKILL_LLAMA_SOURCE)
    find_package(Git REQUIRED)
    if(NOT EXISTS "${QUANTBYSKILL_LLAMA_SOURCE}/ggml/CMakeLists.txt")
        message(FATAL_ERROR "QUANTBYSKILL_LLAMA_SOURCE must point to a llama.cpp checkout")
    endif()
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${QUANTBYSKILL_LLAMA_SOURCE}" rev-parse HEAD
        OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    if(NOT revision STREQUAL QUANTBYSKILL_LLAMA_REVISION)
        message(FATAL_ERROR "Expected llama.cpp ${QUANTBYSKILL_LLAMA_REVISION}, found ${revision}")
    endif()
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${QUANTBYSKILL_LLAMA_SOURCE}"
        status --porcelain --untracked-files=all -- ggml
        OUTPUT_VARIABLE changes OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    if(changes)
        message(FATAL_ERROR "The pinned local GGML directory has changes")
    endif()
    add_subdirectory("${QUANTBYSKILL_LLAMA_SOURCE}/ggml" "${CMAKE_CURRENT_BINARY_DIR}/ggml")
else()
    FetchContent_Declare(quantbyskill_llama
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_TAG ${QUANTBYSKILL_LLAMA_REVISION}
        SOURCE_SUBDIR ggml)
    FetchContent_MakeAvailable(quantbyskill_llama)
endif()
