add_executable(matrix_bench src/matrix_bench.cu src/eigen_bench.cpp src/bench_main.cpp)
target_include_directories(matrix_bench PRIVATE include)
target_link_libraries(matrix_bench PRIVATE work2_core Eigen3::Eigen benchmark::benchmark)
