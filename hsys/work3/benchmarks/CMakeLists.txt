find_package(benchmark CONFIG REQUIRED)

add_executable(matrix_bench src/matrix_bench.cu src/bench_main.cpp)
target_include_directories(matrix_bench PRIVATE include)
target_link_libraries(matrix_bench PRIVATE work3_core benchmark::benchmark)
