cmake_minimum_required(VERSION 3.16)
project(dezero_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(dezero_core
    src/backend.cpp
    src/conv.cpp
    src/data.cpp
    src/function.cpp
    src/nn.cpp
    src/ops.cpp
    src/tensor.cpp
    src/variable.cpp
)
target_include_directories(dezero_core PUBLIC include)
target_compile_options(dezero_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(autograd_smoke examples/autograd_smoke.cpp)
target_link_libraries(autograd_smoke PRIVATE dezero_core)

add_executable(spiral_train examples/spiral_train.cpp)
target_link_libraries(spiral_train PRIVATE dezero_core)

add_executable(benchmark_matmul examples/benchmark_matmul.cpp)
target_link_libraries(benchmark_matmul PRIVATE dezero_core)

enable_testing()
add_executable(test_autograd tests/test_autograd.cpp)
target_link_libraries(test_autograd PRIVATE dezero_core)
add_test(NAME test_autograd COMMAND test_autograd)

add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE dezero_core)
add_test(NAME test_tensor COMMAND test_tensor)

add_executable(test_nn tests/test_nn.cpp)
target_link_libraries(test_nn PRIVATE dezero_core)
add_test(NAME test_nn COMMAND test_nn)

add_executable(test_data tests/test_data.cpp)
target_link_libraries(test_data PRIVATE dezero_core)
add_test(NAME test_data COMMAND test_data)

add_executable(test_conv tests/test_conv.cpp)
target_link_libraries(test_conv PRIVATE dezero_core)
add_test(NAME test_conv COMMAND test_conv)

add_executable(test_backend tests/test_backend.cpp)
target_link_libraries(test_backend PRIVATE dezero_core)
add_test(NAME test_backend COMMAND test_backend)
