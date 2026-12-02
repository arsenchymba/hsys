#pragma once

#include "data.cuh"

#include <memory>

namespace work1 {

template<class T>
class VectorView {
    T* data_ = nullptr;
    std::size_t size_ = 0;

public:
    __host__ __device__ VectorView() noexcept = default;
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

template<class T>
class Vector {
    std::shared_ptr<Data<T>> data_;
    VectorView<T> view_;

public:
    explicit Vector(std::size_t n)
        : data_(std::make_shared<Data<T>>(n)), view_(data_->data(), n) {}

    Vector(const Vector&) noexcept = default;
    Vector& operator=(const Vector&) noexcept = default;

    Vector(Vector&& other) noexcept
        : data_(std::move(other.data_)),
          view_(std::exchange(other.view_, VectorView<T>{})) {}

    Vector& operator=(Vector&& other) noexcept {
        if (this != &other) {
            data_ = std::move(other.data_);
            view_ = std::exchange(other.view_, VectorView<T>{});
        }
        return *this;
    }

    std::size_t size() const noexcept { return view_.size(); }

    // data() on a moved-from Vector is invalid. Do not replace or resize
    // the allocation via data(), since views refer to its original buffer.
    Data<T>& data() noexcept { return *data_; }
    const Data<T>& data() const noexcept { return *data_; }
    VectorView<T>& view() noexcept { return view_; }
    const VectorView<T>& view() const noexcept { return view_; }

    VectorView<const T> read_view() const noexcept {
        return {data_ ? data().data() : nullptr, size()};
    }
};

template<class T>
__global__ void kernel_vecadd(VectorView<const T> a,
                              VectorView<const T> b,
                              VectorView<T> out) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < out.size()) {
        out[i] = a[i] + b[i];
    }
}

template<class T>
void add_into(const Vector<T>& a, const Vector<T>& b, Vector<T>& out,
              cudaStream_t stream = nullptr) {
    if (a.size() != b.size() || out.size() != a.size()) {
        throw std::invalid_argument("Vector addition: size mismatch");
    }
    if (out.size() == 0) {
        return;
    }
    constexpr unsigned threads = 128;
    const std::size_t blocks = 1 + (out.size() - 1) / threads;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("Vector addition: grid is too large");
    }
    kernel_vecadd<T><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
        a.read_view(), b.read_view(), out.view());
    cuda_check(cudaGetLastError(), "kernel_vecadd launch");
}

template<class T>
Vector<T> operator+(const Vector<T>& a, const Vector<T>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector addition: size mismatch");
    }
    Vector<T> out(a.size());
    add_into(a, b, out);
    return out;
}

}  // namespace work1
