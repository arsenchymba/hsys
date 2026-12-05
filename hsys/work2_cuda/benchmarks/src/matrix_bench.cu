#include "work2/matrix.cuh"
#include "sizes.hpp"
#include <benchmark/benchmark.h>
#include <vector>

namespace {
using work2::Matrix;
using work2::cuda_check;

class Event {
    cudaEvent_t event_{};
public:
    Event() { cuda_check(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() { (void)cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get() const noexcept { return event_; }
};

void CUDA_matmul(benchmark::State& state) {
    try {
        const auto n = static_cast<std::size_t>(state.range(0));
        Matrix<float> a(n, n), b(n, n), c(n, n);
        {
            const std::vector<float> ha(n * n, 0.25f), hb(n * n, 0.125f);
            a.data().copy_from_host(ha.data());
            b.data().copy_from_host(hb.data());
        }
        Event start, stop;
        work2::multiply_into(a, b, c);
        cuda_check(cudaStreamSynchronize(nullptr), "CUDA warm-up");

        const int batch = n <= 64 ? 16 : 1;
        for (auto _ : state) {
            cuda_check(cudaEventRecord(start.get()), "cudaEventRecord start");
            for (int i = 0; i < batch; ++i) work2::multiply_into(a, b, c);
            cuda_check(cudaEventRecord(stop.get()), "cudaEventRecord stop");
            cuda_check(cudaEventSynchronize(stop.get()), "cudaEventSynchronize stop");
            float ms = 0;
            cuda_check(cudaEventElapsedTime(&ms, start.get(), stop.get()), "cudaEventElapsedTime");
            state.SetIterationTime(static_cast<double>(ms) * 1e-3 / batch);
        }
    } catch (const std::exception& e) {
        state.SkipWithError(e.what());
    }
}

[[maybe_unused]] const auto* reg_cuda = [] {
    auto* b = benchmark::RegisterBenchmark("CUDA_matmul", CUDA_matmul);
    for (int n : sizes) b->Arg(n);
    return b->UseManualTime()->Unit(benchmark::kMicrosecond);
}();
} // namespace
