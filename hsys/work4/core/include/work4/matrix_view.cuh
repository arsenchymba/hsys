#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <type_traits>

namespace work4 {

// Non-owning view of a contiguous row-major matrix in device memory.
template<class T>
class MatrixView {
    T* data_ = nullptr;
    std::size_t nrows_ = 0;
    std::size_t ncols_ = 0;

public:
    __host__ __device__ constexpr MatrixView() noexcept = default;
    __host__ __device__ constexpr MatrixView(T* data, std::size_t rows,
                                            std::size_t cols) noexcept
        : data_(data), nrows_(rows), ncols_(cols) {}

    __host__ __device__ std::size_t size() const noexcept { return nrows_ * ncols_; }
    __host__ __device__ std::size_t nrows() const noexcept { return nrows_; }
    __host__ __device__ std::size_t ncols() const noexcept { return ncols_; }

    __host__ __device__ T* data() const noexcept { return data_; }

    __device__ T& operator[](std::size_t i) noexcept { return data_[i]; }
    __device__ const T& operator[](std::size_t i) const noexcept { return data_[i]; }

    __device__ T& operator()(std::size_t row, std::size_t col) noexcept {
        return (*this)[row * ncols_ + col];
    }

    __device__ const T& operator()(std::size_t row, std::size_t col) const noexcept {
        return (*this)[row * ncols_ + col];
    }
};

static_assert(std::is_trivially_copyable_v<MatrixView<float>>);
static_assert(std::is_trivially_copyable_v<MatrixView<const __half>>);
static_assert(std::is_trivially_copyable_v<MatrixView<const float>>);

} // namespace work4
