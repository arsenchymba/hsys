add_executable(vecred_tests src/vecred_tests.cpp)
target_link_libraries(vecred_tests PRIVATE work5_reduction Eigen3::Eigen GTest::gtest)
add_test(NAME vecred_tests COMMAND vecred_tests)
