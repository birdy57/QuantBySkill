cmake_minimum_required(VERSION 3.24)
project(quantbyskill VERSION 0.1.0 LANGUAGES C CXX)

include(CTest)
include(cmake/GGML.cmake)
find_package(OpenSSL 3.0 REQUIRED COMPONENTS Crypto)

add_library(quantbyskill_core STATIC
    src/model/gguf.cpp
    src/profiler/imatrix.cpp
    src/profiler/static.cpp
    src/codecs/score.cpp
    src/backends/cpu.cpp
    src/backends/reference.cpp)
target_compile_features(quantbyskill_core PUBLIC cxx_std_20)
set_target_properties(quantbyskill_core PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(quantbyskill_core PUBLIC include)
target_link_libraries(quantbyskill_core PUBLIC ggml PRIVATE OpenSSL::Crypto)
target_compile_definitions(quantbyskill_core PRIVATE _FILE_OFFSET_BITS=64)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(quantbyskill_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(quantbyskill src/cli/main.cpp)
set_target_properties(quantbyskill PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(quantbyskill PRIVATE quantbyskill_core)
target_compile_definitions(quantbyskill PRIVATE QUANTBYSKILL_GGML_REVISION="${QUANTBYSKILL_LLAMA_REVISION}")

if(BUILD_TESTING)
    add_executable(quantbyskill_test tests/foundations.cpp)
    target_link_libraries(quantbyskill_test PRIVATE quantbyskill_core)
    add_test(NAME foundations COMMAND quantbyskill_test)
    find_package(Python3 3.10 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME cli COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.py $<TARGET_FILE:quantbyskill>)
    endif()
endif()
