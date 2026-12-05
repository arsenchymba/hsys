// Adapted from the Data implementation in work1; kept local so work4 builds independently.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace work4 {

inline void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

template<class T>
class Data {
    static_assert((std::is_arithmetic_v<T> || std::is_same_v<T, __half>) && !std::is_const_v<T> &&
                  !std::is_volatile_v<T>);
    std::size_t size_ = 0;
    T* data_ = nullptr;

public:
    explicit Data(std::size_t n) : size_(n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::length_error("Data: byte count overflow");
        }
        if (n != 0) {
            void* raw = nullptr;
            cuda_check(cudaMalloc(&raw, n * sizeof(T)), "cudaMalloc");
            data_ = static_cast<T*>(raw);
        }
    }

    Data(const Data& other) : Data(other.size_) {
        if (size_ != 0) {
            cuda_check(cudaMemcpy(data_, other.data_, size_ * sizeof(T),
                                  cudaMemcpyDeviceToDevice), "cudaMemcpy D2D");
        }
    }

    Data(Data&& other) noexcept
        : size_(std::exchange(other.size_, 0)),
          data_(std::exchange(other.data_, nullptr)) {}

    Data& operator=(const Data& other) {
        if (this != &other) {
            Data tmp(other);
            swap(tmp);
        }
        return *this;
    }

    Data& operator=(Data&& other) noexcept {
        if (this != &other) {
            Data tmp(std::move(other));
            swap(tmp);
        }
        return *this;
    }

    ~Data() noexcept {
        if (data_ != nullptr) {
            // A destructor cannot report CUDA failures by throwing.
            (void)cudaFree(data_);
        }
    }

    void swap(Data& other) noexcept {
        std::swap(size_, other.size_);
        std::swap(data_, other.data_);
    }

    std::size_t size() const noexcept { return size_; }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }

    void copy_from_host(const T* host) {
        if (size_ != 0) {
            cuda_check(cudaMemcpy(data_, host, size_ * sizeof(T),
                                  cudaMemcpyHostToDevice), "cudaMemcpy H2D");
        }
    }

    void copy_to_host(T* host) const {
        if (size_ != 0) {
            cuda_check(cudaMemcpy(host, data_, size_ * sizeof(T),
                                  cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        }
    }
};

}  // namespace work4
