#include "work4/matrix.cuh"
#include <Eigen/Core>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace {
using work4::Matrix;
using HalfRows = Eigen::Matrix<Eigen::half, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using FloatRows = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
constexpr float tolerance = 1.0e-2f;

HalfRows sample(int rows, int cols, std::uint32_t seed, float scale) {
    HalfRows result(rows, cols);
    for (Eigen::Index i = 0; i < result.size(); ++i) {
        seed = 1664525u * seed + 1013904223u;
        const int value = static_cast<int>((seed >> 16) % 5u) - 2;
        result.data()[i] = Eigen::half(static_cast<float>(value) * scale);
    }
    return result;
}

void upload(const HalfRows& source, Matrix<__half>& dest) {
    std::vector<__half> host(static_cast<std::size_t>(source.size()));
    for (Eigen::Index i = 0; i < source.size(); ++i) {
        host[static_cast<std::size_t>(i)] = __float2half_rn(static_cast<float>(source.data()[i]));
    }
    dest.data().copy_from_host(host.data());
}

void check_against_eigen(int m, int n, int k, float scale) {
    const HalfRows a = sample(m, k, 12345u, scale);
    const HalfRows b = sample(k, n, 87654u, scale);
    Matrix<__half> da(m, k), db(k, n);
    upload(a, da);
    upload(b, db);
    const Matrix<float> dc = da * db;
    ASSERT_EQ(dc.nrows(), static_cast<std::size_t>(m));
    ASSERT_EQ(dc.ncols(), static_cast<std::size_t>(n));

    FloatRows host(m, n);
    dc.data().copy_to_host(host.data());
    const HalfRows product = a * b;
    const Eigen::MatrixXf expected = product.cast<float>();
    const Eigen::MatrixXf actual = host;
    const float max_error = (actual - expected).cwiseAbs().maxCoeff();
    // Eigen's isApprox uses a relative norm. Enforce absolute tolerance as well.
    EXPECT_TRUE(actual.isApprox(expected, tolerance)) << "Max absolute error: " << max_error;
    EXPECT_LE(max_error, tolerance);
}

class MatrixProduct : public testing::TestWithParam<std::tuple<int, int, int>> {};

TEST_P(MatrixProduct, MatchesEigenHalf) {
    const auto [m, n, k] = GetParam();
    // Binary fractions keep even a half-precision reference sum exact:
    // product coefficients are bounded by 4 and k <= 512.
    check_against_eigen(m, n, k, 1.0f / 16.0f);
}

constexpr std::array test_sizes{16, 32, 64, 128, 256, 512};
std::string matrix_case_name(const testing::TestParamInfo<MatrixProduct::ParamType>& info) {
    const auto [m, n, k] = info.param;
    return "M" + std::to_string(m) + "N" + std::to_string(n) + "K" + std::to_string(k);
}

INSTANTIATE_TEST_SUITE_P(
    RequiredSizes, MatrixProduct,
    testing::Combine(testing::ValuesIn(test_sizes), testing::ValuesIn(test_sizes),
                     testing::ValuesIn(test_sizes)),
    matrix_case_name);

TEST(MatrixExtra, SingleElement) { check_against_eigen(1, 1, 1, 0.25f); }
TEST(MatrixExtra, PartialTilesAndBlocks) { check_against_eigen(35, 69, 19, 0.13f); }

TEST(MatrixExtra, RejectsIncompatibleShapes) {
    const Matrix<__half> a(2, 3), b(4, 2);
    EXPECT_THROW((void)(a * b), std::invalid_argument);
}

TEST(MatrixExtra, ZeroInnerDimensionProducesZeros) {
    const Matrix<__half> a(17, 0), b(0, 32);
    const auto c = a * b;
    ASSERT_EQ(c.nrows(), 17u);
    ASSERT_EQ(c.ncols(), 32u);
    std::vector<float> actual(c.size(), -1.0f);
    c.data().copy_to_host(actual.data());
    EXPECT_EQ(actual, std::vector<float>(c.size(), 0.0f));
}

TEST(MatrixExtra, ZeroRowsStayEmpty) {
    const Matrix<__half> a(0, 2), b(2, 3);
    const auto c = a * b;
    EXPECT_EQ(c.nrows(), 0u);
    EXPECT_EQ(c.ncols(), 3u);
    EXPECT_EQ(c.size(), 0u);
}

TEST(MatrixExtra, MatchesWork3OnExactInputs) {
    constexpr int m = 31, n = 64, k = 33;
    const auto a = sample(m, k, 321u, 1.0f / 16.0f);
    const auto b = sample(k, n, 654u, 1.0f / 16.0f);
    Matrix<__half> ah(m, k), bh(k, n);
    upload(a, ah);
    upload(b, bh);
    const FloatRows host_a = a.cast<float>(), host_b = b.cast<float>();
    Matrix<float> af(m, k), bf(k, n), baseline(m, n);
    af.data().copy_from_host(host_a.data());
    bf.data().copy_from_host(host_b.data());
    work4::multiply_into<work4::MatmulStrategy::SharedFp32>(af, bf, baseline);
    const auto tensor = ah * bh;
    std::vector<float> expected(m * n), actual(m * n);
    baseline.data().copy_to_host(expected.data());
    tensor.data().copy_to_host(actual.data());
    EXPECT_EQ(actual, expected);
}
} // namespace
