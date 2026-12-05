#pragma once

#include "work5/data.cuh"
#include "work5/vector_view.cuh"

namespace work5 {

enum class Reduction { NoBroadcast, WarpBroadcast };

// Preallocated scratch for one stream at a time. The input and workspace
// must stay alive until the enqueued work finishes. Repeated runs in the same
// stream are safe; consume device_result() before the next run overwrites it.
class ReductionPlan {
public:
    explicit ReductionPlan(std::size_t n);
    ReductionPlan(const ReductionPlan&) = delete;
    ReductionPlan& operator=(const ReductionPlan&) = delete;

    void enqueue(Reduction method, VectorView<const float> input,
                 cudaStream_t stream = nullptr);
    const float* device_result() const noexcept { return result_.data(); }

private:
    std::size_t size_;
    Data<float> scratch_a_;
    Data<float> scratch_b_;
    Data<float> result_;
};

// Synchronous convenience functions for use from the host.
float reduce_nobr(VectorView<const float> input);
float reduce_br(VectorView<const float> input);

} // namespace work5
