#include "work5/reduction.cuh"

#include <benchmark/benchmark.h>
#include <cstdint>
#include <exception>
#include <string>

namespace {
using work5::cuda_check;
using work5::Reduction;

class Event {
    cudaEvent_t event_ = nullptr;
public:
    Event() { cuda_check(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() { (void)cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get() const noexcept { return event_; }
};

void run(benchmark::State& state, Reduction method) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const auto bytes = n * sizeof(float);
    try {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
        if (bytes > free_bytes) {
            const std::string reason = "Input needs " + std::to_string(bytes) +
                " bytes; CUDA reports " + std::to_string(free_bytes) + " free";
            state.SkipWithError(reason.c_str());
            return;
        }

        work5::Data<float> input(n);
        work5::ReductionPlan plan(n);
        Event start;
        Event finish;
        // All bytes 0x3f give the same finite, nonzero FP32 input value.
        cuda_check(cudaMemset(input.data(), 0x3f, bytes), "initialize input");
        const work5::VectorView<const float> view{input.data(), n};

        plan.enqueue(method, view);
        cuda_check(cudaDeviceSynchronize(), "warm up reduction");

        const int batch = n <= 65536 ? 16 : 1;
        for (auto _ : state) {
            cuda_check(cudaEventRecord(start.get()), "record start");
            for (int i = 0; i < batch; ++i) {
                plan.enqueue(method, view);
            }
            cuda_check(cudaEventRecord(finish.get()), "record finish");
            cuda_check(cudaEventSynchronize(finish.get()), "wait for finish");
            float ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&ms, start.get(), finish.get()),
                       "compute elapsed time");
            state.SetIterationTime(static_cast<double>(ms) / (1000.0 * batch));
        }
        state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(bytes));
    } catch (const std::exception& error) {
        state.SkipWithError(error.what());
    }
}

void sizes(benchmark::internal::Benchmark* b) {
    for (int exponent = 0; exponent <= 28; ++exponent) {
        b->Arg(std::int64_t{8} << exponent);
    }
}

void Reduce_nobr(benchmark::State& s) { run(s, Reduction::NoBroadcast); }
void Reduce_br(benchmark::State& s) { run(s, Reduction::WarpBroadcast); }

BENCHMARK(Reduce_nobr)->Apply(sizes)->UseManualTime()->Unit(benchmark::kMicrosecond);
BENCHMARK(Reduce_br)->Apply(sizes)->UseManualTime()->Unit(benchmark::kMicrosecond);
} // namespace

BENCHMARK_MAIN();
