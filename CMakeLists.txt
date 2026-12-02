cmake_minimum_required(VERSION 3.24)
project(work1_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(GTest REQUIRED)
find_package(benchmark CONFIG REQUIRED)

add_library(work1_cuda INTERFACE)
target_include_directories(work1_cuda INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(work1_cuda INTERFACE CUDA::cudart)

enable_testing()
add_executable(vector_tests tests/vector_tests.cu tests/test_main.cpp)
target_link_libraries(vector_tests PRIVATE work1_cuda Eigen3::Eigen GTest::gtest)
include(GoogleTest)
gtest_discover_tests(vector_tests DISCOVERY_MODE PRE_TEST)

add_executable(vector_bench benchmarks/vector_bench.cu benchmarks/eigen_bench.cpp)
target_link_libraries(vector_bench PRIVATE work1_cuda Eigen3::Eigen benchmark::benchmark_main)