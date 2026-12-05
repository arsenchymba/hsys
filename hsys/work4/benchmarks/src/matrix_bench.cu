#include "work4/matrix.cuh"
#include "sizes.hpp"
#include <benchmark/benchmark.h>
#include <exception>
#include <vector>
#include <type_traits>

namespace {
using work4::Matrix;
using work4::cuda_check;

class Event {
    cudaEvent_t event_{};
public:
    Event() { cuda_check(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() { (void)cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get() const noexcept { return event_; }
};

template<work4::MatmulStrategy Strategy>
void CUDA_matmul(benchmark::State& state) {
    try {
        const auto n = static_cast<std::size_t>(state.range(0));
        constexpr bool use_wmma = Strategy == work4::MatmulStrategy::WmmaFp16;
        using Input = std::conditional_t<use_wmma, __half, float>;
        Matrix<Input> a(n, n), b(n, n);
        Matrix<float> c(n, n);
        {
            std::vector<Input> ha(n * n), hb(n * n);
            for (std::size_t i = 0; i < n * n; ++i) {
                const float x = (static_cast<int>((i + i / n) % 17) - 8) / 32.0f;
                const float y = (static_cast<int>((3 * i + i / n) % 19) - 9) / 32.0f;
                if constexpr (use_wmma) {
                    ha[i] = __float2half_rn(x);
                    hb[i] = __float2half_rn(y);
                } else {
                    ha[i] = x;
                    hb[i] = y;
                }
            }
            a.data().copy_from_host(ha.data());
            b.data().copy_from_host(hb.data());
        }
        Event start, stop;
        work4::multiply_into<Strategy>(a, b, c);
        cuda_check(cudaStreamSynchronize(nullptr), "CUDA warm-up");

        const int batch = n <= 64 ? 16 : 1;
        for (auto _ : state) {
            cuda_check(cudaEventRecord(start.get()), "cudaEventRecord start");
            for (int i = 0; i < batch; ++i) work4::multiply_into<Strategy>(a, b, c);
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

[[maybe_unused]] const bool registered = [] {
    auto* shared = benchmark::RegisterBenchmark(
        "CUDA_shmem", CUDA_matmul<work4::MatmulStrategy::SharedFp32>);
    auto* wmma = benchmark::RegisterBenchmark(
        "CUDA_wmma", CUDA_matmul<work4::MatmulStrategy::WmmaFp16>);
    for (auto* benchmark_case : {shared, wmma}) {
        for (int n : sizes) benchmark_case->Arg(n);
        benchmark_case->UseManualTime()->Unit(benchmark::kMicrosecond);
    }
    return true;
}();
} // namespace
