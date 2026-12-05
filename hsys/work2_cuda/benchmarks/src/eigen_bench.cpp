#include "sizes.hpp"
#include <Eigen/Core>
#include <benchmark/benchmark.h>

namespace {
void Eigen_matmul(benchmark::State& state) {
    const auto n = static_cast<Eigen::Index>(state.range(0));
    const Eigen::MatrixXf a = Eigen::MatrixXf::Constant(n, n, 0.25f);
    const Eigen::MatrixXf b = Eigen::MatrixXf::Constant(n, n, 0.125f);
    Eigen::MatrixXf c(n, n);
    c.noalias() = a * b;
    auto* output = c.data();
    benchmark::DoNotOptimize(output);
    for (auto _ : state) {
        c.noalias() = a * b;
        benchmark::ClobberMemory();
    }
}

[[maybe_unused]] const auto* reg_eigen = [] {
    auto* b = benchmark::RegisterBenchmark("Eigen_matmul", Eigen_matmul);
    for (int n : sizes) b->Arg(n);
    return b->UseRealTime()->Unit(benchmark::kMicrosecond);
}();
} // namespace
