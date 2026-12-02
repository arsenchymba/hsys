#include "work1/vector.cuh"

#define EIGEN_NO_CUDA
#include <Eigen/Core>
#include <gtest/gtest.h>

#include <array>
#include <utility>

using work1::Data;
using work1::Vector;

class VectorAddition : public testing::TestWithParam<int> {};

TEST_P(VectorAddition, MatchesEigen) {
    const int n = GetParam();
    Eigen::VectorXf a(n), b(n), got(n);
    for (int i = 0; i < n; ++i) {
        a(i) = static_cast<float>(i % 31 - 15) / 17.0f;
        b(i) = static_cast<float>(i % 13 + 1) / 9.0f;
    }

    Vector<float> x(n), y(n);
    x.data().copy_from_host(a.data());
    y.data().copy_from_host(b.data());
    const auto sum = x + y;
    ASSERT_EQ(sum.size(), static_cast<std::size_t>(n));
    sum.data().copy_to_host(got.data());

    const Eigen::VectorXf expected = a + b;
    constexpr float eps = 1e-6f;
    EXPECT_TRUE(got.isApprox(expected, eps));
    EXPECT_LE((got - expected).cwiseAbs().maxCoeff(), eps);
}

INSTANTIATE_TEST_SUITE_P(RequiredSizes, VectorAddition,
    testing::Values(1, 2, 3, 127, 128, 129, 512, 1024, 1029));

TEST(VectorExtra, EmptyVectors) {
    const Vector<float> a(0), b(0);
    EXPECT_EQ((a + b).size(), 0u);
}

TEST(VectorExtra, RejectsDifferentSizes) {
    const Vector<float> a(1), b(2);
    EXPECT_THROW((void)(a + b), std::invalid_argument);
}

TEST(VectorExtra, CopySharesStorage) {
    const Vector<float> a(2);
    const auto b = a;
    EXPECT_EQ(a.data().data(), b.data().data());
    EXPECT_NE(&a.view(), &b.view());
}

TEST(DataMemory, DeepCopiesAndMoves) {
    const std::array<float, 3> input{1.0f, -2.0f, 3.0f};
    std::array<float, 3> output{};
    Data<float> original(input.size());
    original.copy_from_host(input.data());

    const Data<float> copy(original);
    EXPECT_NE(copy.data(), original.data());
    copy.copy_to_host(output.data());
    EXPECT_EQ(input, output);

    Data<float> assigned(1);
    assigned = copy;
    EXPECT_NE(assigned.data(), copy.data());
    auto* ptr = assigned.data();
    Data<float> moved(std::move(assigned));
    EXPECT_EQ(assigned.size(), 0u);
    EXPECT_EQ(assigned.data(), nullptr);
    EXPECT_EQ(moved.data(), ptr);

    Data<float> target(2);
    target = std::move(moved);
    EXPECT_EQ(moved.size(), 0u);
    EXPECT_EQ(target.data(), ptr);
    target.copy_to_host(output.data());
    EXPECT_EQ(input, output);
}
