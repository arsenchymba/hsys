#include "work1/vector.cuh"
#include "sizes.hpp"

#include <benchmark/benchmark.h>
#include <algorithm>
#include <vector>

namespace {
using work1::Vector;
using work1::cuda_check;

class Event {
    cudaEvent_t id_{};
public:
    Event() { cuda_check(cudaEventCreate(&id_), "cudaEventCreate"); }
    ~Event() { (void)cudaEventDestroy(id_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get() const { return id_; }
};

void CUDA_add(benchmark::State& state) {
    try {
        const auto n = static_cast<std::size_t>(state.range(0));
        Vector<float> a(n), b(n), out(n);
        {
            std::vector<float> host(n, 1.25f);
            a.data().copy_from_host(host.data());
            std::fill(host.begin(), host.end(), -0.75f);
            b.data().copy_from_host(host.data());
        }
        Event begin, end;
        work1::add_into(a, b, out);
        cuda_check(cudaStreamSynchronize(nullptr), "CUDA warmup");

        // Batch only small or medium sizes to reduce the impact of
        // CUDA event timer resolution; normalize to one addition.
        const int batch = n <= 262144 ? 32 : 1;
        for (auto _ : state) {
            cuda_check(cudaEventRecord(begin.get()), "cudaEventRecord start");
            for (int i = 0; i < batch; ++i) {
                work1::add_into(a, b, out);
            }
            cuda_check(cudaEventRecord(end.get()), "cudaEventRecord stop");
            cuda_check(cudaEventSynchronize(end.get()), "cudaEventSynchronize");
            float ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&ms, begin.get(), end.get()),
                       "cudaEventElapsedTime");
            state.SetIterationTime(static_cast<double>(ms) * 1e-3 / batch);
        }
    } catch (const std::exception& e) {
        state.SkipWithError(e.what());
    }
}

[[maybe_unused]] const auto* registration = [] {
    auto* b = benchmark::RegisterBenchmark("CUDA_add", CUDA_add);
    for (auto n : sizes) b->Arg(n);
    return b->UseManualTime()->Unit(benchmark::kMicrosecond);
}();
}  // namespace
