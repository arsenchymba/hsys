add_executable(vecred_bench src/vecred_bench.cpp)
target_link_libraries(vecred_bench PRIVATE work5_reduction benchmark::benchmark)
