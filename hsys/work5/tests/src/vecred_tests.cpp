#include "work5/reduction.cuh"

#include <Eigen/Core>
#include <gtest/gtest.h>
#include <stdexcept>
#include <tuple>

namespace {
using work5::Data;
using work5::Reduction;
using work5::ReductionPlan;
using work5::VectorView;
using HostVector = Eigen::Matrix<float, Eigen::Dynamic, 1>;

float run(Reduction method, VectorView<const float> input) {
    return method == Reduction::NoBroadcast ? work5::reduce_nobr(input)
                                            : work5::reduce_br(input);
}

class RequiredSizes : public testing::TestWithParam<std::tuple<int, Reduction>> {};

TEST_P(RequiredSizes, MatchesEigen) {
    const auto [n, method] = GetParam();
    HostVector values(n);
    for (int i = 0; i < n; ++i) {
        values(i) = static_cast<float>((37 * i + 11) % 97 - 42) / 100.0f;
    }
    Data<float> device(static_cast<std::size_t>(n));
    device.copy_from_host(values.data());
    EXPECT_NEAR(run(method, {device.data(), device.size()}), values.sum(), 1e-4);
}

INSTANTIATE_TEST_SUITE_P(
    BothKernels, RequiredSizes,
    testing::Combine(testing::Values(1, 2, 3, 127, 129, 512, 541, 1037),
                     testing::Values(Reduction::NoBroadcast, Reduction::WarpBroadcast)));

TEST(Extra, EmptyInputProducesZero) {
    EXPECT_NEAR(work5::reduce_nobr({nullptr, 0}), 0.0f, 1e-4);
    EXPECT_NEAR(work5::reduce_br({nullptr, 0}), 0.0f, 1e-4);
}

TEST(Extra, OnePartialWarpWithNonzeroTail) {
    HostVector values = HostVector::Zero(33);
    values(32) = -2.5f;
    Data<float> device(33);
    device.copy_from_host(values.data());
    for (auto method : {Reduction::NoBroadcast, Reduction::WarpBroadcast}) {
        EXPECT_NEAR(run(method, {device.data(), device.size()}), values.sum(), 1e-4);
    }
}

TEST(Extra, ThreePassesAndPlanReuse) {
    constexpr int n = 512 * 513 + 1;
    HostVector values(n);
    for (int i = 0; i < n; ++i) {
        // Exactly representable values keep this test focused on pass indexing.
        values(i) = static_cast<float>(i % 13 - 5) / 8.0f;
    }
    Data<float> device(n);
    device.copy_from_host(values.data());
    ReductionPlan plan(n);
    const VectorView<const float> input{device.data(), device.size()};
    for (auto method : {Reduction::NoBroadcast, Reduction::WarpBroadcast}) {
        plan.enqueue(method, input);
        float got = 0.0f;
        work5::cuda_check(cudaMemcpy(&got, plan.device_result(), sizeof(got),
                                     cudaMemcpyDeviceToHost), "test result D2H");
        EXPECT_NEAR(got, values.sum(), 1e-4);
    }
}

TEST(Extra, RejectsMismatchedPlanSize) {
    ReductionPlan plan(0);
    EXPECT_THROW(plan.enqueue(Reduction::WarpBroadcast, {nullptr, 1}),
                 std::invalid_argument);
}
} // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
