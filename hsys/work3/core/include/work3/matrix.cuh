#pragma once
#include "work3/data.cuh"
#include "work3/matrix_view.cuh"
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <memory>
#include <utility>

namespace work3 {

template<class T>
class Matrix {
    std::shared_ptr<Data<T>> data_;
    MatrixView<T> view_;

    static std::size_t count(std::size_t rows, std::size_t cols) {
        if (cols && rows > std::numeric_limits<std::size_t>::max() / cols) {
            throw std::length_error("Matrix: element count overflow");
        }
        return rows * cols;
    }

public:
    Matrix(std::size_t rows, std::size_t cols)
        : data_(std::make_shared<Data<T>>(count(rows, cols))),
          view_(data_->data(), rows, cols) {}

    Matrix(const Matrix&) noexcept = default;
    Matrix& operator=(const Matrix&) noexcept = default;
    Matrix(Matrix&& other) noexcept
        : data_(std::move(other.data_)), view_(std::exchange(other.view_, MatrixView<T>{})) {}
    Matrix& operator=(Matrix&& other) noexcept {
        if (this != &other) {
            data_ = std::move(other.data_);
            view_ = std::exchange(other.view_, MatrixView<T>{});
        }
        return *this;
    }

    std::size_t size() const noexcept { return view_.size(); }
    std::size_t nrows() const noexcept { return view_.nrows(); }
    std::size_t ncols() const noexcept { return view_.ncols(); }

    // References are for transfers/access, not for replacing the storage or view.
    Data<T>& data() {
        if (!data_) throw std::logic_error("Matrix: no storage after move");
        return *data_;
    }
    const Data<T>& data() const {
        if (!data_) throw std::logic_error("Matrix: no storage after move");
        return *data_;
    }

    MatrixView<T>& view() noexcept { return view_; }
    const MatrixView<T>& view() const noexcept { return view_; }

    Matrix operator*(const Matrix& rhs) const;
};

template<class T>
__global__ void kernel_matmul_naive(MatrixView<const T> a, MatrixView<const T> b,
                                     MatrixView<T> c) {
    const auto col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (row >= c.nrows() || col >= c.ncols()) return;

    T sum{};
    for (std::size_t p = 0; p < a.ncols(); ++p) {
        sum += a(row, p) * b(p, col);
    }
    c(row, col) = sum;
}


enum class MatmulStrategy { Naive, Shared };
inline constexpr unsigned matmul_tile_side = 16;

template<class T, unsigned Tile>
__global__ void kernel_matmul_shmem(MatrixView<const T> a, MatrixView<const T> b,
                                    MatrixView<T> c) {
    __shared__ T tile_a[Tile][Tile];
    __shared__ T tile_b[Tile][Tile];

    const unsigned x = threadIdx.x;
    const unsigned y = threadIdx.y;
    const auto col = static_cast<std::size_t>(blockIdx.x) * Tile + x;
    const auto row = static_cast<std::size_t>(blockIdx.y) * Tile + y;
    const auto k = a.ncols();
    T sum{};

    for (std::size_t first = 0; first < k; first += Tile) {
        const auto col_a = first + x;
        const auto row_b = first + y;
        tile_a[y][x] = row < a.nrows() && col_a < k ? a(row, col_a) : T{};
        tile_b[y][x] = row_b < k && col < b.ncols() ? b(row_b, col) : T{};

        // All threads, including those outside C, take part in both barriers.
        __syncthreads();
        #pragma unroll
        for (unsigned p = 0; p < Tile; ++p) {
            sum += tile_a[y][p] * tile_b[p][x];
        }
        __syncthreads(); // Finish reading before the next tile overwrites shared memory.
    }
    if (row < c.nrows() && col < c.ncols()) {
        c(row, col) = sum;
    }
}

// Same execution path for operator* and GPU benchmark. The caller owns the
// output buffer and must wait before reading/reusing it in a different stream.
template<MatmulStrategy Strategy = MatmulStrategy::Shared, class T>
void multiply_into(const Matrix<T>& a, const Matrix<T>& b, Matrix<T>& c,
                   cudaStream_t stream = nullptr) {
    if (a.ncols() != b.nrows() || c.nrows() != a.nrows() || c.ncols() != b.ncols()) {
        throw std::invalid_argument("Matrix: incompatible shapes for multiplication");
    }
    if (c.size() == 0) return;

    const T* pa = a.data().data();
    const T* pb = b.data().data();
    const T* pc = c.data().data();
    if (pa == pc || pb == pc) {
        throw std::invalid_argument("Matrix: output must not share input storage");
    }

    constexpr unsigned side = matmul_tile_side;
    const auto gx = (c.ncols() - 1) / side + 1;
    const auto gy = (c.nrows() - 1) / side + 1;
    if (gx > 2147483647u || gy > 65535u) {
        throw std::length_error("Matrix: CUDA grid dimensions exceeded");
    }

    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    const dim3 block(side, side);
    const MatrixView<const T> av(pa, a.nrows(), a.ncols());
    const MatrixView<const T> bv(pb, b.nrows(), b.ncols());
    if constexpr (Strategy == MatmulStrategy::Shared) {
        kernel_matmul_shmem<T, side><<<grid, block, 0, stream>>>(av, bv, c.view());
        cuda_check(cudaGetLastError(), "kernel_matmul_shmem");
    } else {
        kernel_matmul_naive<T><<<grid, block, 0, stream>>>(av, bv, c.view());
        cuda_check(cudaGetLastError(), "kernel_matmul_naive");
    }
}

template<class T>
Matrix<T> Matrix<T>::operator*(const Matrix<T>& rhs) const {
    if (ncols() != rhs.nrows()) {
        throw std::invalid_argument("Matrix: left columns must equal right rows");
    }
    Matrix result(nrows(), rhs.ncols());
    multiply_into(*this, rhs, result);
    return result;
}

} // namespace work3
