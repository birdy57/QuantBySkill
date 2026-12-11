cmake_minimum_required(VERSION 3.24)
project(tensotrim VERSION 0.1.0 LANGUAGES C CXX)

include(CTest)
include(cmake/GGML.cmake)
find_package(OpenSSL 3.0 REQUIRED COMPONENTS Crypto)

add_library(tensotrim_core STATIC
    src/model/gguf.cpp
    src/profiler/imatrix.cpp
    src/profiler/static.cpp
    src/codecs/score.cpp
    src/backends/cpu.cpp
    src/backends/reference.cpp)
target_compile_features(tensotrim_core PUBLIC cxx_std_20)
set_target_properties(tensotrim_core PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(tensotrim_core PUBLIC include)
target_link_libraries(tensotrim_core PUBLIC ggml PRIVATE OpenSSL::Crypto)
target_compile_definitions(tensotrim_core PRIVATE _FILE_OFFSET_BITS=64)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tensotrim_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(tensotrim src/cli/main.cpp)
set_target_properties(tensotrim PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(tensotrim PRIVATE tensotrim_core)
target_compile_definitions(tensotrim PRIVATE TENSOTRIM_GGML_REVISION="${TENSOTRIM_LLAMA_REVISION}")

if(BUILD_TESTING)
    add_executable(tensotrim_test tests/foundations.cpp)
    target_link_libraries(tensotrim_test PRIVATE tensotrim_core)
    add_test(NAME foundations COMMAND tensotrim_test)
    find_package(Python3 3.10 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME cli COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.py $<TARGET_FILE:tensotrim>)
    endif()
endif()
