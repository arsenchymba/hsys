#include "work5/reduction.cuh"

namespace work5 {

namespace {
constexpr unsigned block_size = 256;
constexpr unsigned warp_width = 32;
constexpr unsigned max_blocks = 4096;
constexpr std::size_t items_per_block = 2 * block_size;

unsigned block_count(std::size_t n) noexcept {
    const std::size_t needed = n / items_per_block + (n % items_per_block != 0);
    return needed < max_blocks ? static_cast<unsigned>(needed) : max_blocks;
}

__device__ float local_sum(VectorView<const float> input) {
    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * (2 * blockDim.x) + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * (2 * blockDim.x);
    float sum = 0.0f;
    for (std::size_t i = first; i < input.size(); i += stride) {
        sum += input[i];
        if (input.size() - i > blockDim.x) {
            sum += input[i + blockDim.x];
        }
    }
    return sum;
}

__device__ float warp_sum(float value) {
    // Every lane in each participating warp executes every shuffle.
    for (unsigned delta = warp_width / 2; delta != 0; delta /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, delta);
    }
    return value;
}
} // namespace

__global__ void kernel_vecred_nobr(VectorView<const float> input, float* output) {
    __shared__ float partial[block_size];
    const unsigned t = threadIdx.x;
    partial[t] = local_sum(input);
    __syncthreads();

    for (unsigned offset = block_size / 2; offset > 0; offset /= 2) {
        if (t < offset) {
            partial[t] += partial[t + offset];
        }
        __syncthreads();
    }

    if (t == 0) {
        output[blockIdx.x] = partial[0];
    }
}

__global__ void kernel_vecred_br(VectorView<const float> input, float* output) {
    __shared__ float warp_partial[block_size / warp_width];
    const unsigned t = threadIdx.x;
    const unsigned lane = t % warp_width;
    const unsigned warp = t / warp_width;

    const float sum = warp_sum(local_sum(input));
    if (lane == 0) {
        warp_partial[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        const float subtotal = lane < block_size / warp_width ? warp_partial[lane] : 0.0f;
        const float block_total = warp_sum(subtotal);
        if (lane == 0) {
            output[blockIdx.x] = block_total;
        }
    }
}

ReductionPlan::ReductionPlan(std::size_t n)
    : size_(n),
      scratch_a_(block_count(n) > 1 ? block_count(n) : 0),
      scratch_b_(block_count(n) > 1 && block_count(block_count(n)) > 1
                     ? block_count(block_count(n)) : 0),
      result_(1) {}

void ReductionPlan::enqueue(Reduction method, VectorView<const float> input,
                            cudaStream_t stream) {
    if (input.size() != size_) {
        throw std::invalid_argument("ReductionPlan: input size differs from plan");
    }
    if (size_ == 0) {
        cuda_check(cudaMemsetAsync(result_.data(), 0, sizeof(float), stream),
                   "cudaMemsetAsync reduction result");
        return;
    }

    bool write_a = true;
    for (;;) {
        const unsigned blocks = block_count(input.size());
        float* output = blocks == 1 ? result_.data()
                         : (write_a ? scratch_a_.data() : scratch_b_.data());

        switch (method) {
        case Reduction::NoBroadcast:
            kernel_vecred_nobr<<<blocks, block_size, 0, stream>>>(input, output);
            break;
        case Reduction::WarpBroadcast:
            kernel_vecred_br<<<blocks, block_size, 0, stream>>>(input, output);
            break;
        default:
            throw std::invalid_argument("ReductionPlan: unknown method");
        }
        cuda_check(cudaGetLastError(), "launch reduction kernel");

        if (blocks == 1) {
            return;
        }
        input = {output, blocks};
        write_a = !write_a;
    }
}

namespace {
float reduce_sync(Reduction method, VectorView<const float> input) {
    ReductionPlan plan(input.size());
    plan.enqueue(method, input);
    float result = 0.0f;
    cuda_check(cudaMemcpy(&result, plan.device_result(), sizeof(result),
                          cudaMemcpyDeviceToHost), "copy reduction result");
    return result;
}
} // namespace

float reduce_nobr(VectorView<const float> input) {
    return reduce_sync(Reduction::NoBroadcast, input);
}

float reduce_br(VectorView<const float> input) {
    return reduce_sync(Reduction::WarpBroadcast, input);
}

} // namespace work5
