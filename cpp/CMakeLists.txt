cmake_minimum_required(VERSION 3.12)
project(cpp_benchmark)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Homebrew prefix
execute_process(
    COMMAND brew --prefix
    OUTPUT_VARIABLE HOMEBREW_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

# Set ONNX Runtime paths
set(ONNXRUNTIME_ROOT_DIR "${HOMEBREW_PREFIX}/opt/onnxruntime")
set(ONNXRUNTIME_INCLUDE_DIRS "${ONNXRUNTIME_ROOT_DIR}/include/onnxruntime")
set(ONNXRUNTIME_LIB_DIRS "${ONNXRUNTIME_ROOT_DIR}/lib")

# Add cxxopts library using FetchContent (header-only)
include(FetchContent)
FetchContent_Declare(
    cxxopts
    GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git
    GIT_TAG        v3.1.1
)
FetchContent_MakeAvailable(cxxopts)

# Add the executable
add_executable(cpp_benchmark cpp_benchmark.cpp)

# Include directories
target_include_directories(cpp_benchmark PRIVATE ${ONNXRUNTIME_INCLUDE_DIRS})

# Link against ONNX Runtime
find_library(ONNXRUNTIME_LIBRARY
    NAMES libonnxruntime.dylib
    PATHS ${ONNXRUNTIME_LIB_DIRS}
    REQUIRED
)

target_link_libraries(cpp_benchmark PRIVATE ${ONNXRUNTIME_LIBRARY} cxxopts::cxxopts)
