#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>

namespace work5 {

template<class T>
class VectorView {
    T* data_ = nullptr;
    std::size_t size_ = 0;

public:
    __host__ __device__ VectorView() noexcept {}
    __host__ __device__ VectorView(T* ptr, std::size_t n) noexcept
        : data_(ptr), size_(n) {}

    __host__ __device__ std::size_t size() const noexcept { return size_; }

    __device__ T& operator[](std::size_t i) noexcept { return data_[i]; }
    __device__ const T& operator[](std::size_t i) const noexcept {
        return data_[i];
    }

    __device__ T& operator()(std::size_t i) noexcept { return (*this)[i]; }
    __device__ const T& operator()(std::size_t i) const noexcept {
        return (*this)[i];
    }
};

static_assert(std::is_trivially_copyable_v<VectorView<float>>);
static_assert(std::is_trivially_copyable_v<VectorView<const float>>);

} // namespace work5
