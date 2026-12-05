#include "work3/matrix.cuh"
#include <Eigen/Core>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace {
using work3::Matrix;
using RowMatrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
constexpr float tolerance = 1.0e-5f;

RowMatrix sample(int rows, int cols, std::uint32_t seed, float scale) {
    RowMatrix a(rows, cols);
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        seed = 1664525u * seed + 1013904223u;
        a.data()[i] = static_cast<float>(static_cast<int>(seed >> 27) - 16) * scale;
    }
    return a;
}

void check_against_eigen(int m, int n, int k, float scale) {
    const RowMatrix a = sample(m, k, 12345u, scale);
    const RowMatrix b = sample(k, n, 87654u, scale);
    Matrix<float> da(m, k), db(k, n);
    da.data().copy_from_host(a.data());
    db.data().copy_from_host(b.data());

    const auto dc = da * db;
    ASSERT_EQ(dc.nrows(), static_cast<std::size_t>(m));
    ASSERT_EQ(dc.ncols(), static_cast<std::size_t>(n));
    RowMatrix computed(m, n);
    dc.data().copy_to_host(computed.data());

    const Eigen::MatrixXf ea = a;
    const Eigen::MatrixXf eb = b;
    const Eigen::MatrixXf reference = ea * eb;
    const Eigen::MatrixXf actual = computed;
    const float max_abs_error = (actual - reference).cwiseAbs().maxCoeff();

    EXPECT_TRUE(actual.isApprox(reference, tolerance)) << "Max error: " << max_abs_error;
    // isApprox uses a relative norm; check the requested absolute tolerance too.
    EXPECT_LE(max_abs_error, tolerance);
}

class MatrixProduct : public testing::TestWithParam<std::tuple<int, int, int>> {};

TEST_P(MatrixProduct, MatchesEigen) {
    const auto [m, n, k] = GetParam();
    // Dyadic inputs keep products/sums exact in float for these sizes.
    check_against_eigen(m, n, k, 1.0f / 32.0f);
}

constexpr std::array sizes{1, 2, 3, 127, 128, 129, 512};
std::string matrix_case_name(
    const testing::TestParamInfo<MatrixProduct::ParamType>& info) {
    const auto [m, n, k] = info.param;
    return "M" + std::to_string(m) + "N" + std::to_string(n) + "K" + std::to_string(k);
}

INSTANTIATE_TEST_SUITE_P(
    RequiredSizes, MatrixProduct,
    testing::Combine(testing::ValuesIn(sizes), testing::ValuesIn(sizes),
                     testing::ValuesIn(sizes)),
    matrix_case_name);

TEST(MatrixExtra, NonDyadicInputs) {
    check_against_eigen(13, 19, 37, 0.013f);
}

TEST(MatrixExtra, RejectsIncompatibleShapes) {
    const Matrix<float> a(2, 3), b(4, 2);
    EXPECT_THROW((void)(a * b), std::invalid_argument);
}

TEST(MatrixExtra, ZeroInnerDimensionProducesZeros) {
    const Matrix<float> a(2, 0), b(0, 3);
    const auto c = a * b;
    EXPECT_EQ(c.nrows(), 2u);
    EXPECT_EQ(c.ncols(), 3u);
    std::vector<float> actual(c.size(), -1.0f);
    c.data().copy_to_host(actual.data());
    EXPECT_EQ(actual, std::vector<float>(6, 0.0f));
}

TEST(MatrixExtra, ZeroRowsStayEmpty) {
    const Matrix<float> a(0, 2), b(2, 3);
    const auto c = a * b;
    EXPECT_EQ(c.nrows(), 0u);
    EXPECT_EQ(c.ncols(), 3u);
    EXPECT_EQ(c.size(), 0u);
}

TEST(MatrixExtra, CopySharesStorageButNotViewObject) {
    Matrix<float> a(2, 3);
    const Matrix<float> b = a;
    EXPECT_EQ(a.data().data(), b.data().data());
    EXPECT_NE(&a.view(), &b.view());
    EXPECT_EQ(b.view().ncols(), 3u);
    const auto* allocation = a.data().data();
    const auto moved = std::move(a);
    EXPECT_EQ(moved.data().data(), allocation);
    EXPECT_EQ(a.size(), 0u);
}

TEST(MatrixExtra, SharedMatchesNaiveOnPartialTiles) {
    constexpr int m = 17, n = 31, k = 19;
    const auto a = sample(m, k, 321u, 1.0f / 32.0f);
    const auto b = sample(k, n, 654u, 1.0f / 32.0f);
    Matrix<float> da(m, k), db(k, n), baseline(m, n);
    da.data().copy_from_host(a.data());
    db.data().copy_from_host(b.data());
    work3::multiply_into<work3::MatmulStrategy::Naive>(da, db, baseline);
    const auto tiled = da * db;
    std::vector<float> expected(m * n), actual(m * n);
    baseline.data().copy_to_host(expected.data());
    tiled.data().copy_to_host(actual.data());
    EXPECT_EQ(actual, expected);
}

TEST(MatrixExtra, RejectsAliasedOutput) {
    Matrix<float> a(2, 2), b(2, 2);
    auto c = a;
    EXPECT_THROW(work3::multiply_into(a, b, c), std::invalid_argument);
}
} // namespace
