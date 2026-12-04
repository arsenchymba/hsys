#include "sizes.hpp"

#include <Eigen/Core>
#include <benchmark/benchmark.h>

namespace {

void Eigen_add(benchmark::State& state) {
    const auto n = static_cast<Eigen::Index>(state.range(0));
    const Eigen::VectorXf a = Eigen::VectorXf::Constant(n, 1.25f);
    const Eigen::VectorXf b = Eigen::VectorXf::Constant(n, -0.75f);
    Eigen::VectorXf out(n);
    out = a + b;
    auto* dst = out.data();
    benchmark::DoNotOptimize(dst);
    benchmark::ClobberMemory();

    for (auto _ : state) {
        out = a + b;
        benchmark::ClobberMemory();
    }
}

[[maybe_unused]] const auto* registration = [] {
    auto* b = benchmark::RegisterBenchmark("Eigen_add", Eigen_add);
    for (auto n : sizes) b->Arg(n);
    return b->UseRealTime()->Unit(benchmark::kMicrosecond);
}();
}  // namespace
