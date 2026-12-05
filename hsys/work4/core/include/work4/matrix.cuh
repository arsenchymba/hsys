#pragma once
#include "work4/data.cuh"
#include "work4/matrix_view.cuh"
#include <mma.h>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <memory>
#include <utility>

namespace work4 {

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

    // Умножение: FP16 -> FP32 через WMMA, FP32 -> FP32 через shared-memory kernel.
    Matrix<float> operator*(const Matrix<T>& rhs) const;
};

// The FP32 baseline keeps the shared-memory kernel from work3 unchanged.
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

enum class MatmulStrategy { SharedFp32, WmmaFp16 };
inline constexpr unsigned tile = 16;
inline constexpr unsigned warps_x = 4;
inline constexpr unsigned warps_y = 2;
inline constexpr unsigned block_cols = warps_x * tile;
inline constexpr unsigned block_rows = warps_y * tile;
inline constexpr unsigned block_threads = 32 * warps_x * warps_y;

// Eight warps compute a 32x64 output block; each warp owns a 16x16 tile.
// Inputs are row-major FP16, the accumulator and output are FP32.
static __global__ void kernel_matmul_wmma(MatrixView<const __half> a,
                                          MatrixView<const __half> b,
                                          MatrixView<float> c) {
    namespace wmma = nvcuda::wmma;
    __shared__ __align__(32) __half tile_a[block_rows][tile];
    __shared__ __align__(32) __half tile_b[tile][block_cols];
    __shared__ __align__(32) float edge[warps_x * warps_y][tile * tile];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid / 32;
    const unsigned lane = tid % 32;
    const unsigned warp_x = warp / warps_y;
    const unsigned warp_y = warp % warps_y;
    const auto row0 = static_cast<std::size_t>(blockIdx.y) * block_rows;
    const auto col0 = static_cast<std::size_t>(blockIdx.x) * block_cols;
    const auto k = a.ncols();

    wmma::fragment<wmma::matrix_a, tile, tile, tile, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, tile, tile, tile, __half, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, tile, tile, tile, float> cf;
    wmma::fill_fragment(cf, 0.0f);
    for (std::size_t first = 0; first < k; first += tile) {
        for (unsigned i = tid; i < block_rows * tile; i += block_threads) {
            const unsigned r = i / tile, p = i % tile;
            tile_a[r][p] = row0 + r < a.nrows() && first + p < k
                ? a(row0 + r, first + p) : __float2half_rn(0.0f);
        }
        for (unsigned i = tid; i < tile * block_cols; i += block_threads) {
            const unsigned p = i / block_cols, x = i % block_cols;
            tile_b[p][x] = first + p < k && col0 + x < b.ncols()
                ? b(first + p, col0 + x) : __float2half_rn(0.0f);
        }
        __syncthreads();
        wmma::load_matrix_sync(af, &tile_a[warp_y * tile][0], tile);
        wmma::load_matrix_sync(bf, &tile_b[0][warp_x * tile], block_cols);
        wmma::mma_sync(cf, af, bf, cf);
        // No warp may overwrite a shared input tile before its peers read it.
        __syncthreads();
    }

    const auto row = row0 + warp_y * tile;
    const auto col = col0 + warp_x * tile;
    // Conditions are identical for all 32 lanes of the warp.
    if (row >= c.nrows() || col >= c.ncols()) return;
    if (c.nrows() - row >= tile && c.ncols() - col >= tile
        && c.ncols() % tile == 0) {
        // cudaMalloc supplies the base alignment; row and col are multiples of 16.
        wmma::store_matrix_sync(c.data() + row * c.ncols() + col, cf,
                                static_cast<unsigned>(c.ncols()), wmma::mem_row_major);
    } else {
        // A full aligned scratch tile lets individual lanes mask edge writes.
        wmma::store_matrix_sync(edge[warp], cf, tile, wmma::mem_row_major);
        __syncwarp();
        for (unsigned i = lane; i < tile * tile; i += 32) {
            const auto r = row + i / tile, x = col + i % tile;
            if (r < c.nrows() && x < c.ncols()) c(r, x) = edge[warp][i];
        }
    }
}

// Shared launch path for the allocating operator and the allocation-free benchmark.
template<MatmulStrategy Strategy = MatmulStrategy::WmmaFp16, class T>
void multiply_into(const Matrix<T>& a, const Matrix<T>& b, Matrix<float>& c,
                   cudaStream_t stream = nullptr) {
    if (a.ncols() != b.nrows() || c.nrows() != a.nrows() || c.ncols() != b.ncols()) {
        throw std::invalid_argument("Matrix: incompatible shapes for multiplication");
    }
    if (c.size() == 0) return;

    const T* pa = a.data().data();
    const T* pb = b.data().data();
    if constexpr (std::is_same_v<T, float>) {
        const float* pc = c.data().data();
        if (pa == pc || pb == pc) {
            throw std::invalid_argument("Matrix: output must not share input storage");
        }
    }

    constexpr bool use_wmma = Strategy == MatmulStrategy::WmmaFp16;
    constexpr unsigned width = use_wmma ? block_cols : tile;
    constexpr unsigned height = use_wmma ? block_rows : tile;
    const auto gx = (c.ncols() - 1) / width + 1;
    const auto gy = (c.nrows() - 1) / height + 1;
    if (gx > 2147483647u || gy > 65535u ||
        (use_wmma && c.ncols() > std::numeric_limits<unsigned>::max())) {
        throw std::length_error("Matrix: CUDA launch or stride limits exceeded");
    }

    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    const MatrixView<const T> av(pa, a.nrows(), a.ncols());
    const MatrixView<const T> bv(pb, b.nrows(), b.ncols());
    if constexpr (use_wmma) {
        static_assert(std::is_same_v<T, __half>, "WMMA requires FP16 inputs");
        kernel_matmul_wmma<<<grid, block_threads, 0, stream>>>(av, bv, c.view());
        cuda_check(cudaGetLastError(), "kernel_matmul_wmma");
    } else {
        static_assert(std::is_same_v<T, float>, "work3 baseline requires FP32 inputs");
        kernel_matmul_shmem<T, tile><<<grid, dim3(tile, tile), 0, stream>>>(av, bv, c.view());
        cuda_check(cudaGetLastError(), "kernel_matmul_shmem");
    }
}

template<class T>
Matrix<float> Matrix<T>::operator*(const Matrix<T>& rhs) const {
    if (ncols() != rhs.nrows()) {
        throw std::invalid_argument("Matrix: left columns must equal right rows");
    }

    Matrix<float> result(nrows(), rhs.ncols());
    if constexpr (std::is_same_v<T, __half>) {
        multiply_into<MatmulStrategy::WmmaFp16>(*this, rhs, result);
    } else {
        multiply_into<MatmulStrategy::SharedFp32>(*this, rhs, result);
    }
    return result;
}

} // namespace work4